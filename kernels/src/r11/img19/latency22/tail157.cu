#include <string>
// Run one bounded isolated profile against the exact deployed entrypoints.
#include "combined.cuh"
#include "arena22.cuh"
#include <unistd.h>
#include <dlfcn.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <algorithm>
#include <vector>
#include <sys/mman.h>
#include <sched.h>
namespace verify22 {
using H=unsigned short;
constexpr int EXTRA=3, LIMIT=12, ST=EXTRA*2+LIMIT,M=8*5120,LANE=5120;
constexpr int SECTION=21*1024*1024,SETS=6;
#define CK22(expr) do{int e_=int(expr);if(e_!=0){std::fprintf(stderr,"device error %d, at %d\n",e_,__LINE__);std::exit(3);}}while(0)
struct Trial{
 cudaStream_t stream;
 cudaGraph_t graph;
 cudaGraphExec_t exec;
 H *x,*s,*result;
 unsigned *seq,*errors;
 int *flag;
 unsigned char *bank;
 U *clock;
 Region *mapped;combo22::Control state;
};
__device__ inline H value(unsigned seed,unsigned rank,unsigned loc){
 unsigned v=seed+rank*0x91850311u+loc*2280175421u;
 v=(v^(v>>17))*0xbb25e811u;v=v^(v>>13);
 if((v&7)==0)return H(((v&32u)?0x8000u:0u)|((v>>8)&0x7fffu));
 if((v&7)==1)return H((v&0x807fu)|(((v&8)?159u:92u)<<7));
 if((v&511)==0)return 0;
 if((v&2047)==1)return H(0x8001u);
 if((v&1023)==2)return H((v&0x807fu)|(unsigned(82)<<7));
 return H((v&0x807f)|((104+((v>>9)%32))<<7));
}
__global__ void fill(H*x,H*s,H*r,unsigned rnk,unsigned seed,int k,int n){
 const int t=threadIdx.x+blockIdx.x*blockDim.x;
 const int stride=gridDim.x*blockDim.x;
 for(int i=t;i<(k?k:1)*n;i+=stride)x[i]=value(seed,rnk,i);
 for(int i=t;i<n;i+=stride){s[i]=value(seed^6199023u,rnk,i);r[i]=0xffffu;}
}
__device__ inline float from16(unsigned x){return __uint_as_float(x<<16);}
template<int K>__global__ void verify(const H* y,unsigned seed,int n,unsigned*err){
 int wrong=0;
 for(int i=threadIdx.x+blockIdx.x*blockDim.x;i<n;i+=blockDim.x*gridDim.x){
   float global=0.f;
   #pragma unroll 1
   for(int r=0;r<8;r++){
      float local=0.f;
      if constexpr(K==0)local=from16(value(seed,r,i));
      else{
         int row=i/LANE,col=i%LANE;
         #pragma unroll
         for(int j=0;j<6;j++)local=__fadd_rn(local,from16(value(seed,r,(row*6+j)*LANE+col)));
         auto reduced=__float2bfloat16_rn(local);
         auto side=__ushort_as_bfloat16(value(seed^6199023u,r,i));
         local=__bfloat162float(__hadd(side,reduced));
      }
      global=__fadd_rn(global,local);
   }
   wrong+=y[i]!=__bfloat16_as_ushort(__float2bfloat16_rn(global));
 }
 if(wrong)atomicAdd(err,wrong);
}
__global__ void timing(U *p){*p=sweep22::ns();}
__global__ void gap(int dt){sweep22::delay(dt);}
__global__ void consume(WarmList list,ReadBook18 book,int k){
 const int pos=blockIdx.x;
 warm16(list,7,pos,gridDim.x,true);
}
void pin(int i){
 cpu_set_t mask;CPU_ZERO(&mask);CPU_SET(i,&mask);
 if(sched_setaffinity(0,sizeof(mask),&mask))std::exit(7);
}
void live(){if(access("halt",F_OK)==0||access("../stop",F_OK)==0||access("../../pause",F_OK)==0)std::exit(5);}
struct Native {
 using history=int(*)(const Vec*,const Vec*,Vec*,Region*,unsigned*,int,int,cudaStream_t,Plan,int,const WarmList*,int,int,const int*,const ReadBook18*);
 using warm=int(*)(const Vec*,const Vec*,Vec*,Region*,unsigned*,int,int,cudaStream_t,Plan,int,const WarmList*,int,int,const int*);
 history first;
 warm second;
 Native(){
   void *a=dlopen("../../../vr18vk4/vllm_sm80/distributed/librecent.so",RTLD_NOW|RTLD_LOCAL);
   void *b=dlopen("../../../vr18vk4/vllm_sm80/distributed/libselect.so",RTLD_NOW|RTLD_LOCAL);
   assert(a&&b);
   first=(history)dlsym(a,"anticipate18");second=(warm)dlsym(b,"anticipate16b");
   assert(first&&second);
 }
};
Plan chosen(int m,int k){
 if(m==4)return {8,0,3,4700,256,44,1};
 if(m==5)return {8,0,4,4700,256,44,2};
 if(m==6)return {8,0,6,3200,256,44,2};
 if(m==7&&k==0)return {8,0,8,1,256,41,1};
 if(m==8&&k==6)return {8,0,8,3900,256,44,2};
 return {8,0,8,3200,256,44,2};
}
WarmList loadlist(int k,int m,unsigned char* d,int active){
 WarmList z{};
 int used=0;
 auto add=[&](int bytes){if(!active)bytes=256;z.span[z.count++]={d+used,bytes,0};used+=bytes;};
 if(!k){
    add(128*5120*2);add(5120*576);add(288*5120);add(5120*576/32);add(288*5120/32);
 }else{
    add(5120*1792);add(1280*4096);
    if(m<=5){add(5120*1792/32);add(1280*4096/32);}
    if(m==5){add(1024*4096);z.unused=1;}
 }
 assert(used<=(k?SECTION:6<<20)&&admissible(z));return z;
}
void run(int mode,int reps,unsigned seed,int affinity){
 int world=0;CK22(cudaGetDeviceCount(&world));assert(world==8);
 const bool peer=std::getenv("P102_ISOLATED_PEER_CHECK")!=nullptr;
 if(peer)std::exit(32);
 void*handle43=dlopen("./libcombo22.so",RTLD_NOW|RTLD_LOCAL);
 if(!handle43)std::exit(33);
 auto baseline=(decltype(&measured22))dlsym(handle43,"measured22");
 if(!baseline)std::exit(34);
 void*candidate57=dlopen("./librelay57.so",RTLD_NOW|RTLD_LOCAL);
 if(!candidate57)std::exit(55);
 auto altered57=(decltype(&measured22))dlsym(candidate57,"relay57");
 if(!altered57)std::exit(56);
 void*next71=dlopen("./librelay71.so",RTLD_NOW|RTLD_LOCAL);
 if(!next71)std::exit(57);
 auto final71=(decltype(&measured22))dlsym(next71,"relay71");
 if(!final71)std::exit(58);
 arena22::Mapping window[8];
 if(peer)for(int i=0;i<8;i++)window[i].setup(i,8,sizeof(Region),true);
 using Pipe=int(*)(const void*,void*,void*,void*,void*,int,int,cudaStream_t,Plan,U*);
 void* old157=dlopen("../../../vr18k5_flow155/vllm_sm80/distributed/libpipe8.so",RTLD_NOW|RTLD_LOCAL);
 if(!old157)std::exit(3);
 auto pipe=(Pipe)dlsym(old157,"advance");
 if(!pipe)std::exit(4);
 Trial t[8]{};
 size_t bytes=11*sizeof(Region);
 auto mem=(Region*)mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_SHARED,-1,0);
 assert(mem!=MAP_FAILED);
 madvise(mem,bytes,MADV_NOHUGEPAGE);
 for(int r=0;r<8;r++){
   pin(affinity==1?112:(affinity==2||r<2?18:112));
   for(int z=0;z<3;z++)std::memset(mem[z].inputs[r],0,WIDTH);
   std::memset(&mem[3+r],0,sizeof(Region));
 }
 pin(112);
 for(int i=0;i<3;i++){
   std::memset(mem+i,0,offsetof(Region,inputs));std::memset(mem[i].output,0,WIDTH);
 }
 pin(18);
 CK22(cudaHostRegister(mem,bytes,cudaHostRegisterMapped|cudaHostRegisterPortable));
 constexpr int items=ST*M;
 for(int r=0;r<8;r++){
    live();auto &q=t[r];CK22(cudaSetDevice(r));size_t free,total;
    CK22(cudaMemGetInfo(&free,&total));
    if(free<(mode?(555ull<<20):(255ull<<20))){
        fprintf(stderr,"headroom GPU%d %zu MiB",r,free>>20);std::exit(9);
    }
    CK22(cudaStreamCreateWithFlags(&q.stream,cudaStreamNonBlocking));
    CK22(cudaHostGetDevicePointer((void**)&q.mapped,mem,0));
    CK22(cudaMalloc(&q.x,items*6*2));CK22(cudaMalloc(&q.s,items*2));CK22(cudaMalloc(&q.result,items*2));
    CK22(cudaMalloc(&q.errors,4));CK22(cudaMalloc(&q.clock,16));
    CK22(cudaMalloc(&q.seq,1024));CK22(cudaMemset(q.seq,0,1024));
    CK22(cudaMalloc(&q.flag,128));
    std::vector<int> flags(32);flags[1]=mode?7:0;flags[2]=mode?1:0;
    for(int i=0;i<5;i++)flags[8+i]=i;
    CK22(cudaMemcpy(q.flag,flags.data(),128,cudaMemcpyHostToDevice));
    if(mode){CK22(cudaMalloc(&q.bank,SETS*SECTION));CK22(cudaMemset(q.bank,0x35+r,SETS*SECTION));}
    else q.bank=(unsigned char*)q.x;
    auto &spec=q.state;spec.host=q.mapped+1;spec.enabled=q.flag;
    spec.epoch=q.seq+64;spec.peerSequence=nullptr;
    for(int j=0;j<8;j++)spec.peers.p[j]=nullptr;
    spec.peer_tiles=0;spec.peer_pace=0;spec.peer_style=0;spec.peer_weight=0;
    if(peer)CK22(cudaMemset(spec.peers.p[r],0,sizeof(Region)));
    CK22(cudaDeviceSynchronize());
    size_t after;CK22(cudaMemGetInfo(&after,&total));
    std::fprintf(stderr,"context %d %zu %zu\n",r,free>>20,after>>20);
    if(after<(350ull<<20))std::exit(9);
 }
 puts("world,rows,skew,rep,mode,k,prefetch,median_us,max_us,min_us,checks,width");
 std::mt19937 gen(seed);std::vector<int> jobs;

 const struct Variant{int method,style,blocks;}specs[]={
  {0,0,0},
  {1,0,0},
  {2,0,0},
  {3,0,0},
  {1,5,24},
  {1,6,24},
  {1,7,24},
  {1,5,48},
  {1,6,48},
  {1,7,48},
  {1,5,64},
  {1,6,64},
  {1,7,64},
  {1,5,96},
  {1,6,96},
  {1,7,96},
  {1,5,128},
  {1,6,128},
  {1,7,128},
  {1,5,192},
  {1,6,192},
  {1,7,192},
  {2,5,24},
  {2,6,24},
  {2,7,24},
  {2,5,48},
  {2,6,48},
  {2,7,48},
  {2,5,64},
  {2,6,64},
  {2,7,64},
  {2,5,96},
  {2,6,96},
  {2,7,96},
  {2,5,128},
  {2,6,128},
  {2,7,128},
  {2,5,192},
  {2,6,192},
  {2,7,192},
  {3,5,24},
  {3,6,24},
  {3,7,24},
  {3,5,48},
  {3,6,48},
  {3,7,48},
  {3,5,64},
  {3,6,64},
  {3,7,64},
  {3,5,96},
  {3,6,96},
  {3,7,96},
  {3,5,128},
  {3,6,128},
  {3,7,128},
  {3,5,192},
  {3,6,192},
  {3,7,192}
 };
 for(int k:{0,1})for(int skew:{0,1550,3500,6900}){
    // Use "rows" as a workload class. The actual AR always has M=7.
    jobs.push_back(k*100000+70000+skew);
 }
 std::shuffle(jobs.begin(),jobs.end(),gen);
 for(int job:jobs){
   int k=job/100000,m=job/10000%10,skew=job%10000;
   int n=m*5120;Plan plan=chosen(m,0);
   std::vector<int> groups;
   for(int arm=0;arm<=3;arm++)groups.push_back(arm);
   std::shuffle(groups.begin(),groups.end(),gen);
   const unsigned fixed43=gen();
   const char* pick=std::getenv("P102_LAYOUTS43");
   for(int impl:groups){
     if(pick&&impl>0){
       const std::string arg=std::string(",")+pick+",";
       if(arg.find(std::string(",")+std::to_string(impl)+",")==std::string::npos)continue;
     }
     live();
     for(int r=0;r<8;r++){
        CK22(cudaSetDevice(r));auto&q=t[r];auto s=q.stream;
        const auto a=specs[k?9:18];
        int blocks=mode?a.blocks:0;
        CK22(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        for(int step=0;step<ST;step++){
           const Vec* x=(const Vec*)(q.x+n*step);

           Vec* result=(Vec*)(q.result+n*step);
           unsigned char* bank=q.bank+(mode?(k?(step%SETS)*SECTION:step*(6<<20)):0);
           WarmList table=loadlist(k,m,bank,mode);
           auto u=bank+(mode?8494080:0);
           ReadBook18 pre{u,u+(mode?8192000:0),q.flag+8,q.flag+2,m<=5?4:5,m<=5?4:5};
           if(step==EXTRA)timing<<<1,1,0,s>>>(q.clock);
           if(skew)gap<<<1,1,0,s>>>((step*5+1)%8==r?skew:0);
           const int marker=(impl==1?1:impl==2?(step%6)!=5:impl==3?(step%2):0);
           if(!marker)CK22(pipe(x,result,q.mapped,mem,q.seq,r,n*2,s,plan,nullptr));
           else {
              auto kernel=baseline;
              CK22(kernel(x,nullptr,result,q.mapped,q.seq,r,n*2,s,plan,0,&table,a.style,blocks,q.flag,nullptr,&q.state));
           }
           if(mode==1)consume<<<128,256,0,s>>>(table,pre,k);
           if(mode==2){
              // A short intervening kernel between the AR and actual read.
              gap<<<1,1,0,s>>>(3350);
              consume<<<128,256,0,s>>>(table,pre,k);
           }
           if(step==EXTRA+LIMIT-1)timing<<<1,1,0,s>>>(q.clock+1);
        }
        CK22(cudaGetLastError());CK22(cudaStreamEndCapture(s,&q.graph));
        CK22(cudaGraphInstantiate(&q.exec,q.graph,0));CK22(cudaGraphUpload(q.exec,s));CK22(cudaStreamSynchronize(s));
     }
     std::vector<int> measures{impl};
     // No cross-width epoch reuse in this standalone benchmark.
     std::memset(mem,0,bytes);
     for(int r=0;r<8;r++){
        CK22(cudaSetDevice(r));auto &q=t[r];
        CK22(cudaMemset(q.seq,0,1024));if(peer)CK22(cudaMemset(q.state.peers.p[r],0,sizeof(Region)));
        CK22(cudaDeviceSynchronize());
     }
     for(int rep=-2;rep<reps;rep++){
       std::shuffle(measures.begin(),measures.end(),gen);
       for(int mask:measures){
          live();int chose=(rep+2)%2;
          const unsigned key=fixed43+unsigned(41+rep)*9139u;
          for(int r=0;r<8;r++){
             CK22(cudaSetDevice(r));auto &q=t[r];
             CK22(cudaMemcpyAsync(q.flag,&chose,sizeof(int),cudaMemcpyHostToDevice,q.stream));
             CK22(cudaMemsetAsync(q.errors,0,4,q.stream));
             fill<<<256,256,0,q.stream>>>(q.x,q.s,q.result,r,key,0,n*ST);
          }
          for(int r=0;r<8;r++){
             CK22(cudaSetDevice(r));CK22(cudaGraphLaunch(t[r].exec,t[r].stream));
          }
          for(int r=0;r<8;r++){
             CK22(cudaSetDevice(r));auto &q=t[r];
             verify<0><<<768,256,0,q.stream>>>(q.result,key,n*ST,q.errors);
          }
          std::vector<double> times;
          for(int r=0;r<8;r++){
             CK22(cudaSetDevice(r));auto&q=t[r];
             CK22(cudaGetLastError());CK22(cudaStreamSynchronize(q.stream));
             unsigned count;U span[2];CK22(cudaMemcpy(&count,q.errors,4,cudaMemcpyDeviceToHost));
             CK22(cudaMemcpy(span,q.clock,16,cudaMemcpyDeviceToHost));
             unsigned seq[8];
             CK22(cudaMemcpy(seq,q.seq,sizeof(seq),cudaMemcpyDeviceToHost));
             for(int p=0;p<8;p++)if(seq[p]!=unsigned((rep+3)*ST))count++;
             U peerFault=0;if(peer)CK22(cudaMemcpy(&peerFault,&q.state.peers.p[r]->fault[r].v,8,cudaMemcpyDefault));
             if(count||mem[0].fault[r].v||mem[1].fault[r].v||peerFault||span[1]<=span[0]){
                std::fprintf(stderr,"bad word or timeout rank %d k %d m %d mode %d errors=%u\n",r,k,m,mask,count);std::exit(12);
             }
             times.push_back((span[1]-span[0])*.001/LIMIT);
          }
          std::sort(times.begin(),times.end());
          if(rep>=0)std::printf("8,%d,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%d,7\n",k?8:7,skew,rep,mask,k,mode,
                  .5*(times[3]+times[4]),times.back(),times[0],n*ST*8);
       }
       std::fflush(stdout);
     }
     for(int r=0;r<8;r++){CK22(cudaSetDevice(r));CK22(cudaGraphExecDestroy(t[r].exec));CK22(cudaGraphDestroy(t[r].graph));}
   }
 }
 for(int r=0;r<8;r++){
    auto &q=t[r];CK22(cudaSetDevice(r));CK22(cudaStreamDestroy(q.stream));
    CK22(cudaFree(q.x));CK22(cudaFree(q.s));CK22(cudaFree(q.result));CK22(cudaFree(q.errors));
    CK22(cudaFree(q.clock));CK22(cudaFree(q.seq));CK22(cudaFree(q.flag));if(mode)CK22(cudaFree(q.bank));
 }
 CK22(cudaHostUnregister(mem));munmap(mem,bytes);
 if(peer)for(int i=7;i>=0;i--)window[i].release();
}
}
int main(int argc,char**argv){
 if(argc!=6||!std::getenv("AUTHORIZED_IDLE_BENCHMARK")||std::atoi(argv[1])!=8)return 2;
 int phase=atoi(argv[2]),reps=atoi(argv[3]),seed=atoi(argv[4]),numa=atoi(argv[5]);
 if(phase<0||phase>2||reps<1||reps>48||seed<=0||numa<0||numa>2)return 2;
 try{verify22::run(phase,reps,seed,numa);return 0;}
 catch(const std::exception&){return 4;}
}
