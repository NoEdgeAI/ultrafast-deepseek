// Small-message CUDA graph replay. Bounded and isolated, no external data.
#include "shortpipe22.cu"
#include "arena22.cuh"
#include <chrono>
#include <unistd.h>
#include <sys/mman.h>
#include <sched.h>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>
#include <algorithm>
using U64=unsigned long long;
#define CHECK(z) do{cudaError_t rc_=(z);if(rc_!=cudaSuccess){std::fprintf(stderr,"error %d at %d %s\n",int(rc_),__LINE__,cudaGetErrorString(rc_));std::exit(2);}}while(0)
constexpr int STR=65536,B=16,EXTRA=4,TOTAL=B+2*EXTRA;
__device__ __forceinline__ U64 timer19(){
 U64 x;
 asm volatile("mov.u64 %0, %%globaltimer;":"=l"(x));
 return x;
}
__global__ void time_point(U64* slot){*slot=timer19();}
__global__ void pace19(int pause){
 U64 x=timer19();
 while(timer19()-x<(U64)pause){}
}
__device__ __forceinline__ unsigned pattern(unsigned seed,int src,int step,int offset){
 unsigned v=seed+(unsigned)src*953467111u+(unsigned)step*3682936711u+(unsigned)offset*96731183u;
 v=(v^(v>>19))*0x9e3779b9u;
 return v^(v>>12);
}
__global__ void write19(unsigned* x,unsigned seed,int src,int n){
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<TOTAL*n;i+=gridDim.x*blockDim.x)
    x[i]=pattern(seed,src,i/n,i%n);
}
__global__ void check19(const unsigned* y,unsigned seed,int n,int ranks,unsigned* bad){
 int count=0;
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<ranks*TOTAL*n;i+=gridDim.x*blockDim.x)
   count+=y[i]!=pattern(seed,(i/n)%ranks,i/(n*ranks),i%n);
 if(count)atomicAdd(bad,(unsigned)count);
}
struct Rank{
 cudaStream_t st;
 uint4 *x,*y;
 unsigned *seq,*bad;
 U64 *clk;
 Flags *region;little22::Layout tiny;
 cudaGraph_t graph[8];
 cudaGraphExec_t exec[8];
};
Rank r[8];
void pin(int index){
 cpu_set_t s;CPU_ZERO(&s);CPU_SET(index,&s);
 if(sched_setaffinity(0,sizeof(s),&s)){std::perror("affinity");std::exit(3);}
}
template<int N>
void screen(int quick,int nrep,int seed){
 int n=0;CHECK(cudaGetDeviceCount(&n));assert(n==N);
 constexpr int window=524288,bytes=HDR+16*STR+N*window;
 const bool peer=std::getenv("P102_ISOLATED_PEER_CHECK")!=nullptr;
 if(peer)arena22::init(true);
 arena22::Mapping win[N];if(peer)for(int i=0;i<N;i++)win[i].setup(i,N,window,true);
 auto h=(unsigned char*)mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_SHARED|MAP_ANONYMOUS,-1,0);
 assert(h!=MAP_FAILED);
 madvise(h,bytes,MADV_NOHUGEPAGE);
 pin(18);memset(h,0,HDR);memset(h+HDR+16*STR,0,N*window);
 for(int i=0;i<N;i++){
   pin(i<2?18:112);
   for(int g:{i,i+8})memset(h+HDR+g*STR,0,STR);
 }
 pin(18);CHECK(cudaHostRegister(h,bytes,cudaHostRegisterPortable|cudaHostRegisterMapped));
 for(int i=0;i<N;i++){
   if(access("halt",F_OK)==0||access("../stop",F_OK)==0||access("../../pause",F_OK)==0)std::exit(6);
   CHECK(cudaSetDevice(i));auto& q=r[i];size_t free,total;
   CHECK(cudaMemGetInfo(&free,&total));
   // In-service test has its own stricter preflight and limits CUDA allocations.
   if(free < (N==8 ? (133ULL<<20) : (12ULL<<30))){std::fprintf(stderr,"insufficient idle free memory\n");std::exit(3);}
   CHECK(cudaHostGetDevicePointer((void**)&q.region,h,0));
   CHECK(cudaStreamCreateWithFlags(&q.st,cudaStreamNonBlocking));
   CHECK(cudaMalloc(&q.x,TOTAL*STR));CHECK(cudaMalloc(&q.y,TOTAL*STR*N));
   CHECK(cudaMalloc(&q.seq,128));CHECK(cudaMemset(q.seq,0,128));
   for(int j=0;j<N;j++)q.tiny.addr[j]=peer?win[j].template p<U64>():(U64*)((unsigned char*)q.region+HDR+16*STR+j*window);
   if(peer)CHECK(cudaMemset(q.tiny.addr[i],0,window));
   q.tiny.episode=q.seq+4;q.tiny.gate=q.seq+1;q.tiny.cap=16384;

   CHECK(cudaMalloc(&q.bad,4));CHECK(cudaMalloc(&q.clk,16));
   CHECK(cudaDeviceSynchronize());
   size_t post=0;
   CHECK(cudaMemGetInfo(&post,&total));
   char bus[24]={0}; CHECK(cudaDeviceGetPCIBusId(bus,sizeof(bus),i));
   std::fprintf(stderr,"context %d %zu %zu allocated %zu bus %s\n",i,free>>20,post>>20,(free-post)>>20,bus);
   if(free-post>(24ULL<<20)||post<(110ULL<<20))std::exit(5);
 }
 puts("world,bytes,skew_ns,iteration,slot,mode,max_us,mean_us,min_us,checks");
 std::mt19937 generator(seed);std::vector<std::pair<int,int>> jobs;
 for(int size:{16,32,48,96,128,256,512,1024,2048,4096,5120,8192,10240,16384,25584}){
   if(quick&&size!=16&&size!=128&&size!=512&&size!=2048&&size!=16384&&size!=25584)continue;
   for(int delay:{0,4000,12000,24000}){
     if(quick&&delay!=0&&delay!=12000)continue;
     jobs.emplace_back(size,delay);
   }
 }
 std::shuffle(jobs.begin(),jobs.end(),generator);
 for(auto [size,skew]:jobs){
   for(int i=0;i<N;i++){
     CHECK(cudaSetDevice(i));auto& q=r[i];
     if(access("halt",F_OK)==0||access("../stop",F_OK)==0||access("../../pause",F_OK)==0){std::fprintf(stderr,"yield before sample\n");std::exit(6);}
     for(int m:{0,1,2,3,4}){
        q.tiny.method=m<2?0:m-2;
        CHECK(cudaStreamBeginCapture(q.st,cudaStreamCaptureModeThreadLocal));
        for(int b=0;b<TOTAL;b++){
          if(b==EXTRA)time_point<<<1,1,0,q.st>>>(q.clk);
          if(skew)pace19<<<1,1,0,q.st>>>(i==(b*5+1)%N?skew:0);
          if(m==0){CHECK((cudaError_t)small_gather(q.x+b*(size/16),q.y+b*N*(size/16),q.region,h,q.seq,i,size,STR,1,q.st));}
          else{CHECK((cudaError_t)shortpipe22(q.x+b*(size/16),q.y+b*N*(size/16),q.region,h,q.seq,i,size,STR,1,q.st,&q.tiny));}
          if(b==EXTRA+B-1)time_point<<<1,1,0,q.st>>>(q.clk+1);
        }
        CHECK(cudaGetLastError());
        CHECK(cudaStreamEndCapture(q.st,q.graph+m));
        CHECK(cudaGraphInstantiate(q.exec+m,q.graph[m],0));
     }
   }
   for(int rep=-2;rep<nrep;rep++){
      if(access("halt",F_OK)==0||access("../stop",F_OK)==0||access("../../pause",F_OK)==0){std::fprintf(stderr,"yield before graph\n");std::exit(6);}
      int ordinal=0;
      std::vector<int> order={0,1,2,3,4};
      std::shuffle(order.begin(),order.end(),generator);
      for(int m:order){
        unsigned ticket=generator();
        for(int i=0;i<N;i++){
           CHECK(cudaSetDevice(i));auto& q=r[i];
           CHECK(cudaMemsetAsync(q.bad,0,4,q.st));CHECK(cudaMemsetAsync(q.seq+1,m>=2?16:0,4,q.st));
           write19<<<100,256,0,q.st>>>((unsigned*)q.x,ticket,i,size/4);
           CHECK(cudaGetLastError());
        }
        for(int i=0;i<N;i++){
           CHECK(cudaSetDevice(i));auto& q=r[i];
           CHECK(cudaGraphLaunch(q.exec[m],q.st));
        }
        for(int i=0;i<N;i++){
           CHECK(cudaSetDevice(i));auto& q=r[i];
           check19<<<224,256,0,q.st>>>((unsigned*)q.y,ticket,size/4,N,q.bad);
           CHECK(cudaGetLastError());
        }
        double mx=0,mn=1e9,sum=0;
        for(int i=0;i<N;i++){
           CHECK(cudaSetDevice(i));auto& q=r[i];CHECK(cudaStreamSynchronize(q.st));
           unsigned bad=0;U64 span[2];
           CHECK(cudaMemcpy(&bad,q.bad,sizeof(bad),cudaMemcpyDeviceToHost));
           CHECK(cudaMemcpy(span,q.clk,sizeof(span),cudaMemcpyDeviceToHost));
           if(bad||span[1]<=span[0]){std::fprintf(stderr,"invalid data rank=%d variant=%d count=%u\n",i,m,bad);std::exit(4);}
           double us=(span[1]-span[0])*.001/B;
           mx=std::max(mx,us);mn=std::min(mn,us);sum+=us;
        }
        if(rep>=0)std::printf("%d,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%d\n",N,size,skew,rep,ordinal,m,mx,sum/N,mn,N*N*TOTAL*(size/4));
        ordinal++;
      }
      std::fflush(stdout);
   }
   for(int i=0;i<N;i++){
      CHECK(cudaSetDevice(i));
      if(access("halt",F_OK)==0||access("../stop",F_OK)==0||access("../../pause",F_OK)==0){std::fprintf(stderr,"yield before sample\n");std::exit(6);}
     for(int m:{0,1,2,3,4}){CHECK(cudaGraphExecDestroy(r[i].exec[m]));CHECK(cudaGraphDestroy(r[i].graph[m]));}
   }
 }
 for(int i=0;i<N;i++){
   CHECK(cudaSetDevice(i));auto& q=r[i];
   CHECK(cudaStreamDestroy(q.st));
   CHECK(cudaFree(q.x));CHECK(cudaFree(q.y));CHECK(cudaFree(q.bad));CHECK(cudaFree(q.seq));CHECK(cudaFree(q.clk));
 }
 CHECK(cudaHostUnregister(h));munmap(h,bytes);if(peer)for(int r=N-1;r>=0;r--)win[r].release();
}
int main(int argc,char**argv){
 if(argc!=6)return 1;
 int n=atoi(argv[1]),q=1-atoi(argv[2]),r0=atoi(argv[3]),s=atoi(argv[4]);
 if(r0<2||r0>32||q<0||q>1||s<1)return 1;
 if(n==8&&(!std::getenv("AUTHORIZED_IDLE_BENCHMARK")||std::strcmp(std::getenv("AUTHORIZED_IDLE_BENCHMARK"),"1")!=0))return 6;
 if(n==2)return 7;
 else if(n==8)screen<8>(q,r0,s);
 else return 1;
}
