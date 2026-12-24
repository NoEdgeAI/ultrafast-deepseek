// Finite, randomized, non-service A/B microbenchmark, per-word oracle.
#include "stream22.cuh"
#include "ticket22.cuh"
#include "gpuworker24.cuh"
#include <numeric>
#include <unistd.h>
#include <sys/mman.h>
#include <sched.h>
#include <chrono>
#include <random>
#include <cassert>
#include <cstring>
#include <cstdio>
using sweep22::H;
using sweep22::Strategy;
#define TRY22(z) do{auto e_=(z);if(e_!=cudaSuccess){std::fprintf(stderr,"CUDA %d line %d: %s\n",int(e_),__LINE__,cudaGetErrorString(e_));std::exit(2);}}while(0)
constexpr int WARM=5,OBS=18,STEPS=OBS+WARM*2,MAXWORD=8*5120;
struct Device{
 cudaStream_t s;
 H *input,*result;
 Region*shm;
 unsigned*seq,*bad;
 U*clock;
 cudaGraph_t graph;
 cudaGraphExec_t exec;
};
static void bind22(int i){
 cpu_set_t mask;CPU_ZERO(&mask);CPU_SET(i,&mask);
 if(sched_setaffinity(0,sizeof(mask),&mask))std::exit(7);
}
static inline void pause_check(){
 if(access("halt",F_OK)==0||access("../stop",F_OK)==0||access("../../pause",F_OK)==0)std::exit(8);
}
__device__ __forceinline__ unsigned scramble22(unsigned value){
 value=(value^(value>>16))*0x7feb352du;
 value=(value^(value>>15))*0x846ca68bu;
 return value^(value>>16);
}
__device__ __forceinline__ H val22(unsigned salt,int k,int rank){
 unsigned u=scramble22(salt+0xe25a4cb1u*rank+0x34a7c19bu*k);
 if((u&511u)==0)return 0;
 if((u&1023u)==1)return 0x8000;
 if((u&2047u)==2)return H((u>>12)&127u);
 #ifdef EXHAUST22
 if(k<65536)return H(k+rank*10471u);
 #endif
 #ifdef STRESS_ESCAPE
 if((u&63u)==3)return H((u&0x807fu)|((1+(u>>8)%94)<<7));
 if((u&63u)==4)return H((u&0x807fu)|((159+(u>>8)%70)<<7));
 #endif
 #if defined(WIDE23)
 return H((u&0x807f)|((66+((u>>8)%128))<<7));
 #else
 unsigned z=scramble22(u^0xab2377u);
 int exponent=(118+int((salt>>10)%8))-__clz(z|1u)+int((z>>10)%3);
 if((k/77)%2048==9)exponent=41;
 return H((u&0x807fu)|(unsigned(exponent)<<7));
 #endif
}
__global__ void data22(H*x,H*y,int rank,unsigned salt,int n){
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){
    x[i]=val22(salt,i,rank);
    y[i]=0xffff;
 }
}
template<int N>__global__ void compare22(const H* y,unsigned salt,int n,unsigned* diff){
 unsigned bad=0;
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){
   float total=0.f;
   #pragma unroll
   for(int r=0;r<N;r++)total=__fadd_rn(total,__uint_as_float(unsigned(val22(salt,i,r))<<16));
   bad+=y[i]!=__bfloat16_as_ushort(__float2bfloat16_rn(total));
 }
 if(bad)atomicAdd(diff,bad);
}
__global__ void time22(U* out){*out=sweep22::ns();}
__global__ void gap22(unsigned n){sweep22::delay(n);}
std::vector<Strategy> menu(int phase,int n){
 std::vector<Strategy> v{{0,0,0,0,0,0,0,0}};
 // Two device-only controls plus the previous independent stripe entry.
 v.push_back({1,4,256,0,750,1100,850,2});
 v.push_back({2,8,256,0,375,1100,850,2});
 int idx=2;
 for(int policy:{11,12,13})for(int workers:{16,24,32,48}){
    if(n==2&&workers>32)continue;
    if(phase==0&&workers!=16&&workers!=32)continue;
    v.push_back({++idx,8,256,policy,300,1200,32,workers});
    v.push_back({++idx,16,128,policy,85,1900,0,workers});
    if(phase==2){
      v.push_back({++idx,8,256,policy,0,3000,16,workers});
      v.push_back({++idx,4,512,policy,850,900,24,workers});
    }
 }
 return v;
}
template<int N>void execute22(int phase,int reps,int seed,int profile){
 int nr=0;TRY22(cudaGetDeviceCount(&nr));assert(nr==N);
 pause_check();
 auto h=(Region*)mmap(nullptr,(2*sizeof(Region)),PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_SHARED,-1,0);
 assert(h!=MAP_FAILED);
 madvise(h,(2*sizeof(Region)),MADV_NOHUGEPAGE);
 bind22(18);
 memset(h,0,offsetof(Region,inputs));
 for(int i=0;i<N;i++){
    bind22(profile==1?112:(profile==2?18:((N==2||i<2)?18:112)));
    memset(h->inputs[i],0,WIDTH);
 }
 bind22(profile==2?18:(N==8?112:18));memset(h->output,0,WIDTH);
 bind22(18);
 TRY22(cudaHostRegister(h,(2*sizeof(Region)),cudaHostRegisterMapped|cudaHostRegisterPortable));
 Device d[N];
 for(int r=0;r<N;r++){
    pause_check();
    TRY22(cudaSetDevice(r));auto &q=d[r];size_t free,total;
    TRY22(cudaMemGetInfo(&free,&total));
    if(free<(N==8?(118ull<<20):(4ull<<30))){std::fprintf(stderr,"headroom\n");std::exit(3);}
    TRY22(cudaStreamCreateWithFlags(&q.s,cudaStreamNonBlocking));
    TRY22(cudaHostGetDevicePointer((void**)&q.shm,h,0));
    TRY22(cudaMalloc(&q.input,STEPS*MAXWORD*sizeof(H)));
    TRY22(cudaMalloc(&q.result,STEPS*MAXWORD*sizeof(H)));
    TRY22(cudaMalloc(&q.bad,sizeof(unsigned)));
    TRY22(cudaMalloc(&q.seq,64*sizeof(unsigned)));
    TRY22(cudaMalloc(&q.clock,2*sizeof(U)));
    TRY22(cudaDeviceSynchronize());
    size_t remain;TRY22(cudaMemGetInfo(&remain,&total));
    std::fprintf(stderr,"context %d %zu %zu\n",r,free>>20,remain>>20);
    if(remain<(N==8?(96ull<<20):(4ull<<30))||free-remain>(24ull<<20))std::exit(3);
 }
 std::vector<std::pair<int,int>> jobs;
 for(int row:{4,5,6,7,8})for(int delay:{0,3500,7600}){
    if((phase==0&&(row==5||row==7))||delay==7600)continue;
    jobs.emplace_back(row,delay);
 }
 std::mt19937 gen(seed);
 std::shuffle(jobs.begin(),jobs.end(),gen);
 auto configs=menu(phase,N);
 puts("world,rows,skew,rep,mode,tiles,threads,style,pace,initial,drain,weight,median_us,max_us,min_us,checks");
 for(auto job:jobs){
    auto [rows,skew]=job;
    const int m=rows*5120;
    std::shuffle(configs.begin(),configs.end(),gen);
    for(auto cfg:configs){
      for(int r=0;r<N;r++){
        pause_check();
        auto& q=d[r];TRY22(cudaSetDevice(r));
        TRY22(cudaStreamBeginCapture(q.s,cudaStreamCaptureModeThreadLocal));
        for(int step=0;step<STEPS;step++){
            if(step==WARM)time22<<<1,1,0,q.s>>>(q.clock);
            if(skew)gap22<<<1,1,0,q.s>>>(r==(step*5+1)%N?skew:0);
            if(service24::dispatch<N>(cfg,q.input+step*m,q.result+step*m,q.shm,h,q.seq,r,rows,q.s)){
                std::fprintf(stderr,"launch configuration error\n");std::exit(4);
            }
            if(step==WARM+OBS-1)time22<<<1,1,0,q.s>>>(q.clock+1);
        }
        TRY22(cudaGetLastError());TRY22(cudaStreamEndCapture(q.s,&q.graph));
        TRY22(cudaGraphInstantiate(&q.exec,q.graph,0));
        TRY22(cudaGraphUpload(q.exec,q.s));
        TRY22(cudaStreamSynchronize(q.s));
      }
      void*crew=nullptr;
      for(int rep=-1;rep<reps;rep++){
        pause_check();
        const unsigned salt=gen();
        if(rep<0){
           std::memset(h,0,(2*sizeof(Region)));
           if(cfg.style>=11){
              crew=threads24(h,N,cfg.weight,m/4,cfg.style-10,profile,(reps+1)*STEPS,cfg.drain);
              if(!crew){std::fprintf(stderr,"workers unavailable\\n");std::exit(21);}
           }
        }
        for(int r=0;r<N;r++){
           auto& q=d[r];TRY22(cudaSetDevice(r));
           if(rep<0){TRY22(cudaMemsetAsync(q.seq,0,64*sizeof(unsigned),q.s));}
           TRY22(cudaMemsetAsync(q.bad,0,sizeof(unsigned),q.s));
           data22<<<192,256,0,q.s>>>(q.input,q.result,r,salt,m*STEPS);
        }
        for(int r=0;r<N;r++){
           TRY22(cudaSetDevice(r));TRY22(cudaGraphLaunch(d[r].exec,d[r].s));
        }
        std::vector<double> times;
        for(int r=0;r<N;r++){
           auto& q=d[r];TRY22(cudaSetDevice(r));
           compare22<N><<<384,256,0,q.s>>>(q.result,salt,STEPS*m,q.bad);
           TRY22(cudaGetLastError());
        }
        for(int r=0;r<N;r++){
           auto& q=d[r];TRY22(cudaSetDevice(r));TRY22(cudaStreamSynchronize(q.s));
           unsigned bad;U timing[2];
           TRY22(cudaMemcpy(&bad,q.bad,sizeof(bad),cudaMemcpyDeviceToHost));
           TRY22(cudaMemcpy(timing,q.clock,sizeof(timing),cudaMemcpyDeviceToHost));
           if(bad||h->fault[r].v||timing[1]<=timing[0]){
              std::fprintf(stderr,"fault: rank %d mode %d count %d fence %llu\n",r,cfg.key,bad,h->fault[r].v);
              std::exit(10);
           }
           times.push_back(.001*(timing[1]-timing[0])/OBS);
        }
        std::sort(times.begin(),times.end());
        if(rep>=0)std::printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%d\n",
            N,rows,skew,rep,cfg.key,cfg.tiles,cfg.threads,cfg.style,cfg.skew,cfg.initial,cfg.drain,cfg.weight,
            .5*(times[N/2-1]+times[N/2]),times.back(),times[0],STEPS*m*N);
      }
      if(crew&&finish24(crew)!=0){std::fprintf(stderr,"worker phase interrupted\\n");std::exit(23);}
      std::fflush(stdout);
      for(int r=0;r<N;r++){
         auto&q=d[r];TRY22(cudaSetDevice(r));TRY22(cudaGraphExecDestroy(q.exec));TRY22(cudaGraphDestroy(q.graph));
      }
    }
 }
 for(int r=0;r<N;r++){
    auto&q=d[r];TRY22(cudaSetDevice(r));
    TRY22(cudaStreamDestroy(q.s));TRY22(cudaFree(q.input));TRY22(cudaFree(q.result));TRY22(cudaFree(q.bad));TRY22(cudaFree(q.clock));TRY22(cudaFree(q.seq));
 }
 TRY22(cudaHostUnregister(h));munmap(h,(2*sizeof(Region)));
}
int main(int argc,char**argv){
 if(argc!=6||!std::getenv("AUTHORIZED_IDLE_BENCHMARK"))return 2;
 int n=atoi(argv[1]),phase=atoi(argv[2]),num=atoi(argv[3]),seed=atoi(argv[4]),profile=atoi(argv[5]);
 if((phase!=0&&phase!=1&&phase!=2)||num<1||num>32||seed<=0||profile<0||profile>3)return 1;
 if(n==2)execute22<2>(phase,num,seed,profile);else if(n==8)execute22<8>(phase,num,seed,profile);else return 1;
}
