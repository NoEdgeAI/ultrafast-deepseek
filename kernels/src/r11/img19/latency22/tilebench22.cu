// Compare the real installed MX89 projection and legacy reduction, the
// independent in-band variant and fused projection send on the same data.
// Explicit analytical CPU reduction after the actual reference projection.
#include "tile22.cuh"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <random>
#include <unistd.h>
#include <dlfcn.h>
#include <sys/mman.h>
#include <sched.h>
namespace benchWO22 {
using H=unsigned short;
constexpr int D=5120,K=1024, WS=D*K, SC=WS/32;
constexpr int WARM=3,N=12,ST=WARM*2+N;
constexpr int MEMORY=21*1024*1024;
#define T22(z) do{int rc_=int(z);if(rc_!=0){fprintf(stderr,"code %d at %d\n",rc_,__LINE__);std::exit(3);}}while(0)
inline void tick(){
 if(access("halt",F_OK)==0||access("../stop",F_OK)==0||access("../../pause",F_OK)==0)std::exit(6);
}
inline void pin(int cpu){
 cpu_set_t mask;CPU_ZERO(&mask);CPU_SET(cpu,&mask);
 if(sched_setaffinity(0,sizeof(mask),&mask))std::exit(9);
}
struct Slot{
  cudaStream_t s;
  unsigned char *w,*sc,*bank;
  H *x,*base,*project,*out,*check;
  U *tm,*order;
  unsigned *bad,*seq;
  int *flag;
  Region* mapped;
  cudaGraph_t g;
  cudaGraphExec_t launch;
};
struct Engine {
   using dot=int(*)(const void*,const void*,const void*,const void*,void*,int,int,int,int,int,cudaStream_t);
   using reduce=int(*)(const Vec*,const Vec*,Vec*,Region*,unsigned*,int,int,cudaStream_t,Plan,int,const WarmList*,int,int,const int*,const ReadBook18*);
   dot proj;reduce old;
   Engine(){
     void*p=dlopen("../../../vr18vk4/vllm/model_executor/kernels/linear/mxfp8/libmx9.so",RTLD_NOW|RTLD_LOCAL);
     void*q=dlopen("../../../vr18vk4/vllm_sm80/distributed/librecent.so",RTLD_NOW|RTLD_LOCAL);
     assert(p&&q);
     proj=(dot)dlsym(p,"mx9");
     old=(reduce)dlsym(q,"anticipate18");
     assert(proj&&old);
   }
};
static inline float val(H x){
 unsigned i=unsigned(x)<<16;float z;memcpy(&z,&i,4);return z;
}
static inline H cast(float x){
 unsigned z;memcpy(&z,&x,4);return H((z+32767u+((z>>16)&1u))>>16);
}
__device__ __forceinline__ unsigned hash22(unsigned n){
 n=(n^(n>>16))*0x21f0aaadu;n=(n^(n>>15))*0x735a2d97u;
 return n^(n>>15);
}
__global__ void generate(unsigned char*w,unsigned char*sc,H*x,int sets,unsigned salt){
 int stride=blockDim.x*gridDim.x,base=blockDim.x*blockIdx.x+threadIdx.x;
 for(int j=base;j<WS*sets;j+=stride){
   unsigned v=hash22(j+salt);
   w[j]=(v&0x80u)|(16u+((v>>9)%100));
 }
 for(int j=base;j<SC*sets;j+=stride)
    sc[j]=111u+hash22(j*0x66afb7u+salt)%10;
 for(int j=base;j<8*K*ST;j+=stride){
    unsigned v=hash22(j*0x549af1u+salt);
    unsigned expo=110+((v>>8)%25);
    if((j%K)/32==3)expo=78+((v>>8)%6);
    x[j]=H((v&0x807fu)|(expo<<7));
 }
}
__global__ void confirm(const H*local,const H*ref,const H*global,const H*expected,int n,unsigned*err){
 unsigned bad=0;
 for(int j=blockDim.x*blockIdx.x+threadIdx.x;j<n;j+=gridDim.x*blockDim.x){
   bad+=local[j]!=ref[j];bad+=global[j]!=expected[j];
 }
 if(bad)atomicAdd(err,bad);
}
__global__ void time_at(U*t){*t=sweep22::ns();}
__global__ void gap(int ns){sweep22::delay(ns);}
WarmList warm(unsigned char*p,bool enabled){
 WarmList z{};int used=0;
 for(int len:{384*5120*2,5120*576,288*5120,5120*576/32,288*5120/32}){
   if(!enabled)len=256;
   z.span[z.count++]={p+used,len,0};used+=len;
 }
 assert(admissible(z));return z;
}
Plan normal(int m){
 if(m==4)return {8,0,3,4700,256,44,1};
 if(m==5)return {8,0,4,4700,256,44,2};
 if(m==6)return {8,0,6,3200,256,44,2};
 if(m==7)return {8,0,8,1,256,41,1};
 return {8,0,8,3200,256,44,2};
}
struct Option {int id,mode,bands,ratio,pace;};
std::vector<Option> options(int stage){
 std::vector<Option> choices{{0,-2,0,0,0},{1,-1,0,0,0}};
 int num=1;
 for(int mode:{0,1,2,3}){
     for(int bands:{2,4,8}){
         if(stage==0&&bands!=4)continue;
         for(int ratio:{1,2}){
            if(stage==0&&ratio!=1)continue;
            int delay=(mode&2)?0:1350/bands;
            choices.push_back({++num,mode,bands,ratio,delay});
         }
     }
 }
 return choices;
}
void run(int phase,int reps,int seed){
 int n=0;T22(cudaGetDeviceCount(&n));assert(n==8);
 assert(!std::getenv("P102_ISOLATED_PEER_CHECK"));
 Engine api;Slot card[8]{};
 int sets=phase?14:1;bool warmup=phase==2;
 size_t extent=3*sizeof(Region);
 auto* area=(Region*)mmap(nullptr,extent,PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_SHARED,-1,0);
 assert(area!=MAP_FAILED);
 madvise(area,extent,MADV_NOHUGEPAGE);
 for(int i=0;i<8;i++){
    pin(i<2?18:112);
    for(int u=0;u<3;u++)memset(area[u].inputs[i],0,WIDTH);
 }
 for(int u=0;u<3;u++){memset(area+u,0,offsetof(Region,inputs));memset(area[u].output,0,WIDTH);}
 pin(18);T22(cudaHostRegister(area,extent,cudaHostRegisterMapped|cudaHostRegisterPortable));
 int words=8*D*ST;
 for(int r=0;r<8;r++){
    tick();T22(cudaSetDevice(r));
    auto&q=card[r];size_t before,total;
    T22(cudaMemGetInfo(&before,&total));
    if(before<(phase?(325ULL<<20):(134ULL<<20)))std::exit(8);
    T22(cudaStreamCreateWithFlags(&q.s,cudaStreamNonBlocking));
    T22(cudaHostGetDevicePointer((void**)&q.mapped,area,0));
    T22(cudaMalloc(&q.w,sets*WS));T22(cudaMalloc(&q.sc,sets*SC));
    T22(cudaMalloc(&q.x,8*K*ST*2));
    T22(cudaMalloc(&q.base,words*2));T22(cudaMalloc(&q.project,words*2));
    T22(cudaMalloc(&q.out,words*2));T22(cudaMalloc(&q.check,words*2));
    T22(cudaMalloc(&q.tm,16));T22(cudaMalloc(&q.order,256));T22(cudaMalloc(&q.seq,1024));
    T22(cudaMalloc(&q.bad,4));T22(cudaMalloc(&q.flag,128));
    int flags[32]={1,7,1};for(int i=0;i<5;i++)flags[8+i]=i;
    T22(cudaMemcpy(q.flag,flags,sizeof(flags),cudaMemcpyHostToDevice));
    if(warmup){T22(cudaMalloc(&q.bank,MEMORY));T22(cudaMemset(q.bank,0x45,MEMORY));}else q.bank=q.w;
    generate<<<1024,256,0,q.s>>>(q.w,q.sc,q.x,sets,unsigned(seed+31597*r));
    T22(cudaDeviceSynchronize());size_t after;
    T22(cudaMemGetInfo(&after,&total));
    fprintf(stderr,"context %d %zu %zu\n",r,before>>20,after>>20);
    if(after<(phase?(236ULL<<20):(111ULL<<20)))std::exit(8);
 }
 std::mt19937 rng(seed);
 std::vector<int> widths=phase?std::vector<int>{4,5,6,7,8}:std::vector<int>{4,6,8};
 std::shuffle(widths.begin(),widths.end(),rng);
 puts("world,rows,skew,rep,mode,delivery,tiles,weight,pace,warm,sets,max_us,mean_us,min_us,checks");
 for(int m:widths){
    tick();
    int n=m*D,sz=n*ST;std::vector<float> sum(sz,0.f);
    std::vector<H> expected(sz);
    for(int r=0;r<8;r++){
       T22(cudaSetDevice(r));auto&q=card[r];
       for(int b=0;b<ST;b++)T22(api.proj(q.x+b*m*K,nullptr,q.w+(b%sets)*WS,q.sc+(b%sets)*SC,q.base+b*n,m,D,K,8,2,q.s));
       T22(cudaStreamSynchronize(q.s));
       T22(cudaMemcpy(expected.data(),q.base,sz*2,cudaMemcpyDeviceToHost));
       for(int i=0;i<sz;i++){float y=val(expected[i]);assert(std::isfinite(y));sum[i]+=y;}
    }
    for(int i=0;i<sz;i++)expected[i]=cast(sum[i]);
    for(int r=0;r<8;r++){
       T22(cudaSetDevice(r));auto&q=card[r];
       T22(cudaMemcpy(q.check,expected.data(),sz*2,cudaMemcpyHostToDevice));
    }
    auto opts=options(phase);
    for(int skew:{0,3500}){
      std::shuffle(opts.begin(),opts.end(),rng);
      for(auto opt:opts){
        tick();memset(area,0,extent);
        for(int r=0;r<8;r++){
           T22(cudaSetDevice(r));auto&q=card[r];
           T22(cudaMemset(q.order,0,256));T22(cudaMemset(q.seq,0,1024));T22(cudaDeviceSynchronize());
           T22(cudaStreamBeginCapture(q.s,cudaStreamCaptureModeThreadLocal));
           WarmList list=warm(q.bank,warmup);int blocks=warmup?(m==7?96:128):0;
           auto u=q.bank+(warmup?8494080:0);
           ReadBook18 hist{u,u+(warmup?8192000:0),q.flag+8,q.flag+2,m<=5?4:5,m<=5?4:5};
           Plan plan=normal(m);
           for(int step=0;step<ST;step++){
              if(step==WARM)time_at<<<1,1,0,q.s>>>(q.tm);
              if(skew)gap<<<1,1,0,q.s>>>((step*5+2)%8==r?skew:0);
              auto*x=q.x+step*m*K;auto*w=q.w+(step%sets)*WS,*sc=q.sc+(step%sets)*SC;
              auto*raw=q.project+step*n;auto*out=q.out+step*n;
              if(opt.mode<0){
                T22(api.proj(x,nullptr,w,sc,raw,m,D,K,8,2,q.s));
                if(opt.mode==-2)T22(api.old((Vec*)raw,nullptr,(Vec*)out,q.mapped,q.seq,r,n*2,q.s,plan,0,&list,7,blocks,q.flag+1,&hist));
                else{
                    combo22::Control ctrl{};
                    ctrl.host=q.mapped+1;ctrl.enabled=q.flag;ctrl.epoch=(unsigned*)q.order;
                    T22(measured22((Vec*)raw,nullptr,(Vec*)out,q.mapped,q.seq,r,n*2,q.s,plan,0,&list,7,blocks,q.flag+1,&hist,&ctrl));
                }
              }else{
                tile22::Mailbox box{q.mapped+1,q.order,r,opt.bands,opt.ratio,opt.pace};
                T22(tile22::send(x,w,sc,raw,m,opt.mode,box,q.s));
                tile22::finish<<<opt.bands+blocks,256,0,q.s>>>((U*)raw,(U*)out,m,box,list,hist);
              }
              if(step==WARM+N-1)time_at<<<1,1,0,q.s>>>(q.tm+1);
           }
           T22(cudaGetLastError());T22(cudaStreamEndCapture(q.s,&q.g));T22(cudaGraphInstantiate(&q.launch,q.g,0));
           T22(cudaGraphUpload(q.launch,q.s));T22(cudaStreamSynchronize(q.s));
        }
        for(int rep=-2;rep<reps;rep++){
          tick();
          for(int r=0;r<8;r++){
             T22(cudaSetDevice(r));auto&q=card[r];
             T22(cudaMemsetAsync(q.bad,0,4,q.s));
             T22(cudaMemsetAsync(q.project,0xff,2*sz,q.s));T22(cudaMemsetAsync(q.out,0xff,2*sz,q.s));
          }
          for(int r=0;r<8;r++){T22(cudaSetDevice(r));T22(cudaGraphLaunch(card[r].launch,card[r].s));}
          for(int r=0;r<8;r++){
             T22(cudaSetDevice(r));auto&q=card[r];confirm<<<768,256,0,q.s>>>(q.project,q.base,q.out,q.check,sz,q.bad);
          }
          double hi=0,low=1e9,avg=0;
          for(int r=0;r<8;r++){
             T22(cudaSetDevice(r));auto&q=card[r];T22(cudaStreamSynchronize(q.s));
             U ticks[2];unsigned bad=0;
             T22(cudaMemcpy(ticks,q.tm,16,cudaMemcpyDeviceToHost));T22(cudaMemcpy(&bad,q.bad,4,cudaMemcpyDeviceToHost));
             if(bad||area[0].fault[r].v||area[1].fault[r].v||ticks[1]<=ticks[0]){
                fprintf(stderr,"rejected mode=%d rank=%d m=%d rep=%d wrong=%u\n",opt.id,r,m,rep,bad);std::exit(12);
             }
             double z=.001*(ticks[1]-ticks[0])/N;
             avg+=z/8;hi=std::max(hi,z);low=std::min(low,z);
          }
          if(rep>=0)printf("8,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%d\n",
              m,skew,rep,opt.id,opt.mode,opt.bands,opt.ratio,opt.pace,int(warmup),sets,hi,avg,low,sz*16);
        }
        for(int r=0;r<8;r++){
            T22(cudaSetDevice(r));auto&q=card[r];T22(cudaGraphExecDestroy(q.launch));T22(cudaGraphDestroy(q.g));
        }
        fflush(stdout);
      }
    }
 }
 for(int r=0;r<8;r++){
    T22(cudaSetDevice(r));auto&q=card[r];T22(cudaStreamDestroy(q.s));
    if(warmup)T22(cudaFree(q.bank));
    T22(cudaFree(q.w));T22(cudaFree(q.sc));T22(cudaFree(q.x));T22(cudaFree(q.base));T22(cudaFree(q.project));
    T22(cudaFree(q.out));T22(cudaFree(q.check));T22(cudaFree(q.tm));T22(cudaFree(q.order));T22(cudaFree(q.seq));
    T22(cudaFree(q.bad));T22(cudaFree(q.flag));
 }
 T22(cudaHostUnregister(area));munmap(area,extent);
}
}
int main(int argc,char**argv){
 if(argc!=6||!std::getenv("AUTHORIZED_IDLE_BENCHMARK")||std::atoi(argv[1])!=8)return 1;
 int phase=std::atoi(argv[2]),reps=std::atoi(argv[3]),seed=std::atoi(argv[4]);
 if(phase<0||phase>2||reps<1||reps>25||seed<=0)return 2;
 benchWO22::run(phase,reps,seed);return 0;
}
