// Check long-lived local guard allocations at high VRAM utilization.
// The only cross-device writes are to explicitly mapped windows. No peer
// pointer is created for CUDA heap, checkpoint memory or unrelated devices.
#include "arena22.cuh"
#include <vector>
#include <algorithm>
#include <memory>
#include <fstream>
#include <string>
#include <unistd.h>
using arena22::rt;
using U=unsigned long long;
using W=unsigned;
constexpr size_t MIB=1u<<20;
constexpr size_t CHUNK=512*MIB;
constexpr int MAX_RANKS=8;
__device__ __forceinline__ U code(U n,U key){
 U v=n+key*0x9e3779b97f4a7c15ull+0x197a167236a324ull;
 v=(v^(v>>30))*0xbf58476d1ce4e5b9ull;
 v=(v^(v>>27))*0x94d049bb133111ebull;
 return v^(v>>31);
}
template<bool Check>
__global__ void local_signature(U*p,unsigned n,U key,U*bad){
 unsigned long long diff=0;
 for(unsigned j=threadIdx.x+blockIdx.x*blockDim.x;j<n;j+=gridDim.x*blockDim.x){
    U expect=code(j,key);
    if constexpr(Check)diff+=expect!=p[j];
    else p[j]=expect;
 }
 if constexpr(Check)if(diff)atomicAdd(bad,diff);
}
__global__ void push_line(U*p,W stride,W begin,W len,W src,U seed){
 for(W j=threadIdx.x+blockIdx.x*blockDim.x;j<len;j+=gridDim.x*blockDim.x){
   W k=stride*src+begin+j;
   p[k]=code(k,seed);
 }
}
__global__ void verify_window(const U*p,W n,W stride,W begin,W len,int count,int owner,U seed,U*bad){
 U diff=0;
 for(W j=threadIdx.x+blockIdx.x*blockDim.x;j<n;j+=gridDim.x*blockDim.x){
    int rank=j/stride;W idx=j%stride;
    U where=rank<count&&idx>=begin&&idx<begin+len?(seed+1+rank):seed;
    U expect=code(j,where+U(owner)*317);
    diff+=p[j]!=expect;
 }
 if(diff)atomicAdd(bad,diff);
}
static void barrier(int world,const char*op){
 for(int r=0;r<world;r++){rt(cudaSetDevice(r),"device barrier");rt(cudaDeviceSynchronize(),op);}
}
struct Card{
 int rank=-1;
 std::vector<U*> segments;
 size_t chunk=CHUNK;
 U*bad=nullptr;
 void start(int id,bool peer){
    rt(cudaSetDevice(id),"guard device");rank=id;
    rt(cudaMalloc(&bad,8),"error counter");
    rt(cudaMemset(bad,0,8),"error clear");
    size_t avail,total;
    rt(cudaMemGetInfo(&avail,&total),"headroom");
    if(peer&&(avail<45500*MIB||total<47000*MIB))throw std::runtime_error("not a free 48G card");
    if(!peer){chunk=64*MIB;if(avail<5*1024*MIB)throw std::runtime_error("low RAM");}
 }
 void fill(int target){
    rt(cudaSetDevice(rank),"fill device");
    while(int(segments.size())<target){
        size_t avail,total;rt(cudaMemGetInfo(&avail,&total),"before guard");
        if(avail<chunk+2304*MIB)throw std::runtime_error("guard headroom");
        U*p=nullptr;rt(cudaMalloc(&p,chunk),"guard allocation");
        int id=segments.size();segments.push_back(p);
        local_signature<false><<<1024,256>>>(p,chunk/8,201017+rank*512+id,bad);
        rt(cudaPeekAtLastError(),"guard init");
    }
 }
 void verify(){
    rt(cudaSetDevice(rank),"verify device");
    for(int i=0;i<int(segments.size());++i)
       local_signature<true><<<1024,256>>>(segments[i],chunk/8,201017+rank*512+i,bad);
    rt(cudaPeekAtLastError(),"guard scan");
 }
 void validate(){
    rt(cudaSetDevice(rank),"guard validation");
    U wrong=~U(0);
    rt(cudaMemcpy(&wrong,bad,8,cudaMemcpyDeviceToHost),"guard readback");
    if(wrong)throw std::runtime_error("nonzero device or guard errors");
 }
 void clean(){
    rt(cudaSetDevice(rank),"release");
    for(auto p:segments)rt(cudaFree(p),"release guard");
    rt(cudaFree(bad),"release counter");
 }
};
bool authorized(){
 const char*permit=std::getenv("P102_ISOLATED_PEER_CHECK");
 if(!permit||std::strcmp(permit,"allocated-windows")!=0)return false;
 std::ifstream file("/proc/cmdline");std::string line;
 std::getline(file,line);
 std::ifstream d("/sys/module/nvidia/version");std::string driver;std::getline(d,driver);
 return driver=="580.173.02" &&line.find("p102_vmm_trial=22")!=std::string::npos&&line.find("iommu=off")!=std::string::npos;
}
void trial(bool peer,int place,int n,int cycles){
 if(peer&&!authorized())throw std::runtime_error("controlled trial only");
 int world=arena22::init(peer);
 if(world<1||world>8||peer&&world<2||(!peer&&world!=1))throw std::runtime_error("wrong group size");
 if(place<0||place>2||cycles<1||cycles>1024||n<1||n>(peer?90:8))throw std::runtime_error("test bounds");
 Card gpu[MAX_RANKS];arena22::Mapping mail[MAX_RANKS];
 for(int r=0;r<world;r++)gpu[r].start(r,peer);
 for(int r=0;r<world;r++)gpu[r].fill(place==0?0:place==1?n/2:n);
 barrier(world,"first fill");
 for(int r=0;r<world;r++)mail[r].setup(r,world,10*MIB,peer);
 for(int r=0;r<world;r++)gpu[r].fill(n);
 barrier(world,"second fill");
 U guard=0,traffic=0,checked=0;
 auto scan=[&](){
    for(int r=0;r<world;r++){gpu[r].verify();guard+=gpu[r].chunk*n/8;}
    barrier(world,"full scan");
    for(int r=0;r<world;r++)gpu[r].validate();
 };
 scan();
 std::printf("resident guard validated ranks=%d MiB/card=%llu placement=%d\n",world,U(gpu[0].chunk*n/MIB),place);
 std::fflush(stdout);
 W size=W(mail[0].bytes/8),stride=size/world;
 if(size%world||stride<4096)throw std::runtime_error("layout");
 for(int j=0;j<cycles;j++){
    if(access("halt",F_OK)==0)throw std::runtime_error("halt");
    U seed=U(j)*16384+7107;
    W begin=1+(j*31)%127;
    W len=(j%3==0?512:(j%3==1?8192:stride-257));
    for(int r=0;r<world;r++){
        rt(cudaSetDevice(r),"owner init");
        local_signature<false><<<256,256>>>(mail[r].p<U>(),size,seed+r*317,gpu[r].bad);
    }
    barrier(world,"local init");
    for(int src=0;src<world;src++){
       rt(cudaSetDevice(src),"sender");
       for(int k=0;k<world;k++){
          int owner=(src+k+j)%world;
          push_line<<<64,256>>>(mail[owner].p<U>(),stride,begin,len,src,seed+1+src+owner*317);
          if(src!=owner)traffic+=len*8;
       }
    }
    barrier(world,"sender visibility");
    for(int r=0;r<world;r++){
       rt(cudaSetDevice(r),"receiver");
       verify_window<<<256,256>>>(mail[r].p<U>(),size,stride,begin,len,world,r,seed,gpu[r].bad);
       checked+=size;
    }
    barrier(world,"receivers");
    for(int r=0;r<world;r++)gpu[r].validate();
    if(j%128==127)scan();
 }
 scan();
 for(int r=world-1;r>=0;r--)mail[r].release();
 scan();
 for(int r=0;r<world;r++)gpu[r].clean();
 std::printf("verified peer=%d devices=%d cycles=%d sent_bytes=%llu owner_words=%llu guard_words=%llu errors=0\n",peer,world,cycles,traffic,checked,guard);
}
int main(int argc,char**argv){
 if(argc!=5)return 1;
 bool peer=std::strcmp(argv[1],"peer")==0;
 if(!peer&&std::strcmp(argv[1],"local")!=0)return 2;
 try{trial(peer,atoi(argv[2]),atoi(argv[3]),atoi(argv[4]));return 0;}
 catch(const std::exception&e){std::fprintf(stderr,"stopped %s\n",e.what());return 4;}
}

