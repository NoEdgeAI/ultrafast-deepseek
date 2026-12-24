// A separate bounded device test. Engine input data are synthetic and the
// installed K4 libraries are opened read-only. Several expert counts and
// groupings share each captured graph. All output words go to the oracle.
#include "combined.cuh"
#include "../experts22/finishmoe22.cuh"
#include <numeric>
#include <algorithm>
#include <random>
#include <string>
#include <vector>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <unistd.h>
#include <sys/mman.h>
#include <sched.h>
#include <dlfcn.h>
namespace ffn22 {
using H=unsigned short;
constexpr int D=5120,K=320,WIDTH_W=K*D/2,WIDTH_S=K*D/32;
constexpr int WARM=2,N=9,ST=WARM*2+N;
constexpr int SCRATCH=2*1024*1024,ROUTE=448,SPACE=20<<20;
#define C22(z) do{int rc_=int(z);if(rc_){fprintf(stderr,"error %d at %d\n",rc_,__LINE__);std::exit(3);}}while(0)
inline void poll_stop(){if(!access("halt",F_OK)||!access("../stop",F_OK)||!access("../../pause",F_OK))std::exit(4);}
inline void pin(int cpu){cpu_set_t mask;CPU_ZERO(&mask);CPU_SET(cpu,&mask);if(sched_setaffinity(0,sizeof(mask),&mask))std::exit(6);}
inline float value(H x){float y;unsigned u=unsigned(x)<<16;memcpy(&y,&u,4);return y;}
inline H round16(float x){unsigned y;memcpy(&y,&x,4);return H((y+32767u+((y>>16)&1u))>>16);}
__device__ __forceinline__ unsigned hash(unsigned x){
 x=(x^(x>>16))*0x21f0aaadu;x=(x^(x>>15))*0x735a2d97u;return x^(x>>15);
}
__global__ void fill(H*x,H*s,unsigned char*w,unsigned char*sc,int e,int rows,unsigned seed){
 int i=blockIdx.x*blockDim.x+threadIdx.x,stride=gridDim.x*blockDim.x;
 for(int j=i;j<e*WIDTH_W;j+=stride)w[j]=j%WIDTH_W>=18*WIDTH_W/20?0:(unsigned char)hash(j+seed);
 for(int j=i;j<e*WIDTH_S;j+=stride)sc[j]=121+hash(j*9337+seed)%6;
 for(int j=i;j<ST*rows*6*K;j+=stride){
    unsigned v=hash(j*47981+seed);
    x[j]=(j%K<288&&(v&7))?H((v&0x8070)|((110+((v>>16)%16))<<7)):0;
 }
 for(int j=i;j<ST*rows*D;j+=stride){
    unsigned v=hash(j*88193+seed);
    s[j]=(v%13)?H((v&0x807f)|((110+((v>>8)%19))<<7)):0;
 }
}
__global__ void verify(const H*raw,const H*base,const H*y,const H*expected,int words,unsigned*bad){
 unsigned errors=0;
 for(int j=threadIdx.x+blockIdx.x*blockDim.x;j<words*6;j+=blockDim.x*gridDim.x){
    errors+=raw[j]!=base[j];if(j<words)errors+=y[j]!=expected[j];
 }
 if(errors)atomicAdd(bad,errors);
}
__global__ void time_at(U*t){*t=sweep22::ns();}
__global__ void skew22(int n){sweep22::delay(n);}
__device__ __forceinline__ int pos(int k,int m){int tile=k/(32*m);return ((k/32)-tile*m)*1280+tile*32+(k&31);}
__global__ void finish(const U*__restrict__ local,U*__restrict__ out,Region*h,U*seq,int rank,int m,int bands,int ratio,int gap,
                       WarmList table,int active){
 int i=blockIdx.x,t=threadIdx.x,T=blockDim.x;
 if(i>=bands){if(active)warm16(table,7,i-bands,gridDim.x-bands,true);return;}
 U step=seq[i]+1;unsigned id=(step-1)%127+1;U tag=ticket22::stamp(id);
 int base=((m*80)*i/bands)*16,end=((m*80)*(i+1)/bands)*16;
 int units=(end-base)/16,den=leg(8,ratio,8);
 int lo=base+16*(units*leg(rank,ratio,8)/den);
 int hi=base+16*(units*leg(rank+1,ratio,8)/den);
 auto*fault=h->fault+rank;
 __syncthreads();
 if(!t){seq[i]=step;sweep22::delay(gap*i);}
 __syncthreads();
 for(int k=lo+t;k<hi;k+=T){
    U v[8];unsigned retry=0;
    #pragma unroll
    for(int d=0;d<8;d++){
       if(d==rank){v[d]=local[pos(k,m)];continue;}
       v[d]=sweep22::load((U*)h->inputs[d]+k);
       retry|=unsigned(!ticket22::fresh(v[d],id))<<d;
    }
    U start=clock64();
    while(retry){
       if(clock64()-start>1500000000ULL){announce(fault,step);break;}
       __nanosleep(66);
       #pragma unroll
       for(int d=0;d<8;d++)if(retry&(1u<<d)){
          v[d]=sweep22::load((U*)h->inputs[d]+k);
          if(ticket22::fresh(v[d],id))retry&=~(1u<<d);
       }
    }
    #pragma unroll
    for(int d=0;d<8;d++)if(d!=rank)v[d]=ticket22::decoded(v[d],(U*)h[1].inputs[d]+k,step,fault);
    U a=ticket22::fsum<8>(v);out[pos(k,m)]=a;
    ticket22::write((U*)h->output+k,(U*)h[1].output+k,a,tag,step);
 }
 __syncthreads();if(!t)sweep22::delay(630);__syncthreads();
 for(int j=base+t;j<end-hi+lo;j+=T){
    int k=j<lo?j:j+hi-lo;
    U got=ticket22::poll((U*)h->output+k,id,fault);
    out[pos(k,m)]=ticket22::decoded(got,(U*)h[1].output+k,step,fault);
 }
}

template<int B>__device__ __forceinline__ void gather54(int order,int begin,int end,int lo,int hi,
    int t,unsigned id,U step,U*in54,U*splout,U*out,Word*error,int m){

    // Issue all loads in a block before polling the stale subset.
    // Full-epoch spill validation remains in decoded().
    const int length=end-hi+lo-begin;
    const int n=(length+255)>>8;
    #pragma unroll 1
    for(int j=0;j<n;j+=B){
        int kk[B];U words[B];unsigned pending=0u;
        #pragma unroll
        for(int a=0;a<B;a++){
            int piece=j+a;
            int bucket=order==1?n-1-piece:order==2?(piece+1==n?0:piece+1):piece;
            int loc=t+bucket*256;
            int off=begin+loc;
            kk[a]=(piece>=n||loc<0||loc>=length)?-1:(off<lo?off:off+hi-lo);
            words[a]=kk[a]<0?0:sweep22::load(in54+kk[a]);
        }
        #pragma unroll
        for(int a=0;a<B;a++)
            if(kk[a]>=0&&!ticket22::fresh(words[a],id))pending|=1u<<a;
        const U stamp=clock64();
        while(pending){
            if(clock64()-stamp>1500000000ULL){announce(error,step);break;}
            __nanosleep(78);
            #pragma unroll
            for(int a=0;a<B;a++)
                if(pending&(1u<<a))words[a]=sweep22::load(in54+kk[a]);
            #pragma unroll
            for(int a=0;a<B;a++)
                if(ticket22::fresh(words[a],id))pending&=~(1u<<a);
        }
        #pragma unroll
        for(int a=0;a<B;a++){
            int k=kk[a];if(k>=0)out[pos(k,m)]=ticket22::decoded(words[a],splout+k,step,error);
        }
    }
}
__global__ void issued54(const U*__restrict__ local,U*__restrict__ out,Region*h,U*seq,int rank,int m,int bands,int ratio,int gap,
                       WarmList table,int active,int order,int batch,int after){
 int i=blockIdx.x,t=threadIdx.x,T=blockDim.x;
 if(i>=bands){if(active)warm16(table,7,i-bands,gridDim.x-bands,true);return;}
 U step=seq[i]+1;unsigned id=(step-1)%127+1;U tag=ticket22::stamp(id);
 int base=((m*80)*i/bands)*16,end=((m*80)*(i+1)/bands)*16;
 int units=(end-base)/16,den=leg(8,ratio,8);
 int lo=base+16*(units*leg(rank,ratio,8)/den);
 int hi=base+16*(units*leg(rank+1,ratio,8)/den);
 auto*fault=h->fault+rank;
 __syncthreads();
 if(!t){seq[i]=step;sweep22::delay(gap*i);}
 __syncthreads();
 for(int k=lo+t;k<hi;k+=T){
    U v[8];unsigned retry=0;
    #pragma unroll
    for(int d=0;d<8;d++){
       if(d==rank){v[d]=local[pos(k,m)];continue;}
       v[d]=sweep22::load((U*)h->inputs[d]+k);
       retry|=unsigned(!ticket22::fresh(v[d],id))<<d;
    }
    U start=clock64();
    while(retry){
       if(clock64()-start>1500000000ULL){announce(fault,step);break;}
       __nanosleep(66);
       #pragma unroll
       for(int d=0;d<8;d++)if(retry&(1u<<d)){
          v[d]=sweep22::load((U*)h->inputs[d]+k);
          if(ticket22::fresh(v[d],id))retry&=~(1u<<d);
       }
    }
    #pragma unroll
    for(int d=0;d<8;d++)if(d!=rank)v[d]=ticket22::decoded(v[d],(U*)h[1].inputs[d]+k,step,fault);
    U a=ticket22::fsum<8>(v);out[pos(k,m)]=a;
    ticket22::write((U*)h->output+k,(U*)h[1].output+k,a,tag,step);
 }

 __syncthreads();if(!t)sweep22::delay(after);__syncthreads();
 #define OUT54(B) gather54<B>(order,base,end,lo,hi,t,id,step,(U*)h->output,(U*)h[1].output,out,fault,m)
 if(batch==2){OUT54(2);}else if(batch==3){OUT54(3);}else{OUT54(5);}
 #undef OUT54
}

__global__ void packsc54(const unsigned char*src,unsigned char*dst,int size){
 for(int k=threadIdx.x+blockIdx.x*blockDim.x;k<size/2;k+=gridDim.x*blockDim.x){
    int i=8*(k/4)+(k%4);
    int a=int(src[i])-112,b=int(src[i+4])-112;
    dst[k]=unsigned(a|(b<<4));
 }
}
using exact54=int(*)(const U*,U*,Region*,U*,int,int,const WarmList*,const int*,int,int,cudaStream_t);
struct Card{
  cudaStream_t s;
  cudaGraph_t graph;cudaGraphExec_t launch;
  H *x,*shared,*base,*raw,*local,*output,*expected;
  int *ids,*locks,*flag;
  unsigned char *w,*sc,*bank,*sc54;float*temp;
  unsigned *bad,*events,*seq;
  U *generation,*epoch,*clk;
  Region*mapped;
};
struct Api{
 exact54 before;
 using original=int(*)(const void*,const void*,const void*,void*,void*,int*,const int*,const int*,const int*,const float*,int,int,int,int,int,cudaStream_t);
 using notify=int(*)(const void*,const void*,const void*,void*,void*,int*,const int*,const int*,const int*,const float*,int,int,int,int,int,cudaStream_t,const end22::Params*);
 using oldreduce=int(*)(const Vec*,const Vec*,Vec*,Region*,unsigned*,int,int,cudaStream_t,Plan,int,const WarmList*,int,int,const int*);
 original orig,group;notify emit;oldreduce legacy;
 static void*symbol(const char*file,const char*name){
     void*h=dlopen(file,RTLD_NOW|RTLD_LOCAL);if(!h){fprintf(stderr,"load %s %s\n",file,dlerror());std::exit(5);}
     void* op=dlsym(h,name);if(!op)std::exit(9);return op;
 }
 Api(){
    before=(exact54)symbol("./libendbus22.so","endbus22");
    orig=(original)symbol("../../../vr18vk4/vllm/model_executor/layers/fused_moe/experts/libshort.so","gemm");
    group=(original)symbol("../experts22/libdown22.so","down22");
    emit=(notify)symbol("../experts22/libscaleend24.so","enddown22");
    legacy=(oldreduce)symbol("../../../vr18vk4/vllm_sm80/distributed/libselect.so","anticipate16b");
 }
};
Plan plan(int m){
 if(m==4)return {8,0,3,4700,256,44,1};
 if(m==5)return {8,0,4,4700,256,44,2};
 if(m==6)return {8,0,6,3200,256,44,2};
 if(m==8)return {8,0,8,3900,256,44,2};
 return {8,0,8,3200,256,44,2};
}
WarmList warm(Card&c,int m,bool full){
    WarmList z{};int len=0;
    auto add=[&](int n){if(!full)n=256;z.span[z.count++]={c.bank+len,n,0};len+=n;};
    add(5120*1792);add(1280*4096);
    if(m<=5){add(5120*1792/32);add(1280*4096/32);}
    if(m==5){add(1024*4096);z.unused=1;}
    assert(admissible(z)&&len<=SPACE);
    return z;
}
struct Option{int slot,mode,bands,ratio,gap,n,order,after;};
std::vector<Option> options(int phase,int m){
    int base=m==6?6:8,ratio=(m==4||m==6)?2:1,g=m==6?333:m==7?250:0;
    std::vector<Option> v{{0,4,base,ratio,g,1,0,630}};
    if(m==4){
       v.push_back({1,4,8,ratio,0,2,0,320});
       v.push_back({2,4,8,ratio,0,2,0,650});
       v.push_back({3,4,8,ratio,0,2,0,980});
       v.push_back({4,4,8,ratio,0,2,1,320});
       v.push_back({5,4,8,ratio,0,2,1,650});
       v.push_back({6,4,8,ratio,0,2,1,980});
       v.push_back({7,4,8,ratio,0,2,2,320});
       v.push_back({8,4,8,ratio,0,2,2,650});
       v.push_back({9,4,8,ratio,0,2,2,980});
       v.push_back({10,4,8,ratio,0,3,0,320});
       v.push_back({11,4,8,ratio,0,3,0,650});
       v.push_back({12,4,8,ratio,0,3,0,980});
       v.push_back({13,4,8,ratio,0,3,1,320});
       v.push_back({14,4,8,ratio,0,3,1,650});
       v.push_back({15,4,8,ratio,0,3,1,980});
       v.push_back({16,4,8,ratio,0,3,2,320});
       v.push_back({17,4,8,ratio,0,3,2,650});
       v.push_back({18,4,8,ratio,0,3,2,980});
       v.push_back({19,4,8,ratio,0,5,0,320});
       v.push_back({20,4,8,ratio,0,5,0,650});
       v.push_back({21,4,8,ratio,0,5,0,980});
       v.push_back({22,4,8,ratio,0,5,1,320});
       v.push_back({23,4,8,ratio,0,5,1,650});
       v.push_back({24,4,8,ratio,0,5,1,980});
       v.push_back({25,4,8,ratio,0,5,2,320});
       v.push_back({26,4,8,ratio,0,5,2,650});
       v.push_back({27,4,8,ratio,0,5,2,980});
       v.push_back({28,4,4,ratio,0,5,0,360});
       v.push_back({29,4,4,ratio,600,5,0,360});
       v.push_back({30,4,4,ratio,0,5,0,720});
       v.push_back({31,4,4,ratio,600,5,0,720});
       v.push_back({32,4,4,ratio,0,5,1,360});
       v.push_back({33,4,4,ratio,600,5,1,360});
       v.push_back({34,4,4,ratio,0,5,1,720});
       v.push_back({35,4,4,ratio,600,5,1,720});
       v.push_back({36,4,5,ratio,0,5,0,360});
       v.push_back({37,4,5,ratio,480,5,0,360});
       v.push_back({38,4,5,ratio,0,5,0,720});
       v.push_back({39,4,5,ratio,480,5,0,720});
       v.push_back({40,4,5,ratio,0,5,1,360});
       v.push_back({41,4,5,ratio,480,5,1,360});
       v.push_back({42,4,5,ratio,0,5,1,720});
       v.push_back({43,4,5,ratio,480,5,1,720});
       v.push_back({44,4,8,ratio,0,5,0,360});
       v.push_back({45,4,8,ratio,300,5,0,360});
       v.push_back({46,4,8,ratio,0,5,0,720});
       v.push_back({47,4,8,ratio,300,5,0,720});
       v.push_back({48,4,8,ratio,0,5,1,360});
       v.push_back({49,4,8,ratio,300,5,1,360});
       v.push_back({50,4,8,ratio,0,5,1,720});
       v.push_back({51,4,8,ratio,300,5,1,720});
    }
    if(m==5){
       v.push_back({1,4,8,ratio,0,2,0,320});
       v.push_back({2,4,8,ratio,0,2,0,650});
       v.push_back({3,4,8,ratio,0,2,0,980});
       v.push_back({4,4,8,ratio,0,2,1,320});
       v.push_back({5,4,8,ratio,0,2,1,650});
       v.push_back({6,4,8,ratio,0,2,1,980});
       v.push_back({7,4,8,ratio,0,2,2,320});
       v.push_back({8,4,8,ratio,0,2,2,650});
       v.push_back({9,4,8,ratio,0,2,2,980});
       v.push_back({10,4,8,ratio,0,3,0,320});
       v.push_back({11,4,8,ratio,0,3,0,650});
       v.push_back({12,4,8,ratio,0,3,0,980});
       v.push_back({13,4,8,ratio,0,3,1,320});
       v.push_back({14,4,8,ratio,0,3,1,650});
       v.push_back({15,4,8,ratio,0,3,1,980});
       v.push_back({16,4,8,ratio,0,3,2,320});
       v.push_back({17,4,8,ratio,0,3,2,650});
       v.push_back({18,4,8,ratio,0,3,2,980});
       v.push_back({19,4,8,ratio,0,5,0,320});
       v.push_back({20,4,8,ratio,0,5,0,650});
       v.push_back({21,4,8,ratio,0,5,0,980});
       v.push_back({22,4,8,ratio,0,5,1,320});
       v.push_back({23,4,8,ratio,0,5,1,650});
       v.push_back({24,4,8,ratio,0,5,1,980});
       v.push_back({25,4,8,ratio,0,5,2,320});
       v.push_back({26,4,8,ratio,0,5,2,650});
       v.push_back({27,4,8,ratio,0,5,2,980});
       v.push_back({28,4,5,ratio,0,5,0,360});
       v.push_back({29,4,5,ratio,480,5,0,360});
       v.push_back({30,4,5,ratio,0,5,0,720});
       v.push_back({31,4,5,ratio,480,5,0,720});
       v.push_back({32,4,5,ratio,0,5,1,360});
       v.push_back({33,4,5,ratio,480,5,1,360});
       v.push_back({34,4,5,ratio,0,5,1,720});
       v.push_back({35,4,5,ratio,480,5,1,720});
       v.push_back({36,4,6,ratio,0,5,0,360});
       v.push_back({37,4,6,ratio,400,5,0,360});
       v.push_back({38,4,6,ratio,0,5,0,720});
       v.push_back({39,4,6,ratio,400,5,0,720});
       v.push_back({40,4,6,ratio,0,5,1,360});
       v.push_back({41,4,6,ratio,400,5,1,360});
       v.push_back({42,4,6,ratio,0,5,1,720});
       v.push_back({43,4,6,ratio,400,5,1,720});
       v.push_back({44,4,10,ratio,0,5,0,360});
       v.push_back({45,4,10,ratio,240,5,0,360});
       v.push_back({46,4,10,ratio,0,5,0,720});
       v.push_back({47,4,10,ratio,240,5,0,720});
       v.push_back({48,4,10,ratio,0,5,1,360});
       v.push_back({49,4,10,ratio,240,5,1,360});
       v.push_back({50,4,10,ratio,0,5,1,720});
       v.push_back({51,4,10,ratio,240,5,1,720});
    }
    if(m==6){
       v.push_back({1,4,6,ratio,333,2,0,320});
       v.push_back({2,4,6,ratio,333,2,0,650});
       v.push_back({3,4,6,ratio,333,2,0,980});
       v.push_back({4,4,6,ratio,333,2,1,320});
       v.push_back({5,4,6,ratio,333,2,1,650});
       v.push_back({6,4,6,ratio,333,2,1,980});
       v.push_back({7,4,6,ratio,333,2,2,320});
       v.push_back({8,4,6,ratio,333,2,2,650});
       v.push_back({9,4,6,ratio,333,2,2,980});
       v.push_back({10,4,6,ratio,333,3,0,320});
       v.push_back({11,4,6,ratio,333,3,0,650});
       v.push_back({12,4,6,ratio,333,3,0,980});
       v.push_back({13,4,6,ratio,333,3,1,320});
       v.push_back({14,4,6,ratio,333,3,1,650});
       v.push_back({15,4,6,ratio,333,3,1,980});
       v.push_back({16,4,6,ratio,333,3,2,320});
       v.push_back({17,4,6,ratio,333,3,2,650});
       v.push_back({18,4,6,ratio,333,3,2,980});
       v.push_back({19,4,6,ratio,333,5,0,320});
       v.push_back({20,4,6,ratio,333,5,0,650});
       v.push_back({21,4,6,ratio,333,5,0,980});
       v.push_back({22,4,6,ratio,333,5,1,320});
       v.push_back({23,4,6,ratio,333,5,1,650});
       v.push_back({24,4,6,ratio,333,5,1,980});
       v.push_back({25,4,6,ratio,333,5,2,320});
       v.push_back({26,4,6,ratio,333,5,2,650});
       v.push_back({27,4,6,ratio,333,5,2,980});
       v.push_back({28,4,6,ratio,0,5,0,360});
       v.push_back({29,4,6,ratio,400,5,0,360});
       v.push_back({30,4,6,ratio,0,5,0,720});
       v.push_back({31,4,6,ratio,400,5,0,720});
       v.push_back({32,4,6,ratio,0,5,1,360});
       v.push_back({33,4,6,ratio,400,5,1,360});
       v.push_back({34,4,6,ratio,0,5,1,720});
       v.push_back({35,4,6,ratio,400,5,1,720});
       v.push_back({36,4,7,ratio,0,5,0,360});
       v.push_back({37,4,7,ratio,342,5,0,360});
       v.push_back({38,4,7,ratio,0,5,0,720});
       v.push_back({39,4,7,ratio,342,5,0,720});
       v.push_back({40,4,7,ratio,0,5,1,360});
       v.push_back({41,4,7,ratio,342,5,1,360});
       v.push_back({42,4,7,ratio,0,5,1,720});
       v.push_back({43,4,7,ratio,342,5,1,720});
       v.push_back({44,4,12,ratio,0,5,0,360});
       v.push_back({45,4,12,ratio,200,5,0,360});
       v.push_back({46,4,12,ratio,0,5,0,720});
       v.push_back({47,4,12,ratio,200,5,0,720});
       v.push_back({48,4,12,ratio,0,5,1,360});
       v.push_back({49,4,12,ratio,200,5,1,360});
       v.push_back({50,4,12,ratio,0,5,1,720});
       v.push_back({51,4,12,ratio,200,5,1,720});
    }
    if(m==7){
       v.push_back({1,4,8,ratio,250,2,0,320});
       v.push_back({2,4,8,ratio,250,2,0,650});
       v.push_back({3,4,8,ratio,250,2,0,980});
       v.push_back({4,4,8,ratio,250,2,1,320});
       v.push_back({5,4,8,ratio,250,2,1,650});
       v.push_back({6,4,8,ratio,250,2,1,980});
       v.push_back({7,4,8,ratio,250,2,2,320});
       v.push_back({8,4,8,ratio,250,2,2,650});
       v.push_back({9,4,8,ratio,250,2,2,980});
       v.push_back({10,4,8,ratio,250,3,0,320});
       v.push_back({11,4,8,ratio,250,3,0,650});
       v.push_back({12,4,8,ratio,250,3,0,980});
       v.push_back({13,4,8,ratio,250,3,1,320});
       v.push_back({14,4,8,ratio,250,3,1,650});
       v.push_back({15,4,8,ratio,250,3,1,980});
       v.push_back({16,4,8,ratio,250,3,2,320});
       v.push_back({17,4,8,ratio,250,3,2,650});
       v.push_back({18,4,8,ratio,250,3,2,980});
       v.push_back({19,4,8,ratio,250,5,0,320});
       v.push_back({20,4,8,ratio,250,5,0,650});
       v.push_back({21,4,8,ratio,250,5,0,980});
       v.push_back({22,4,8,ratio,250,5,1,320});
       v.push_back({23,4,8,ratio,250,5,1,650});
       v.push_back({24,4,8,ratio,250,5,1,980});
       v.push_back({25,4,8,ratio,250,5,2,320});
       v.push_back({26,4,8,ratio,250,5,2,650});
       v.push_back({27,4,8,ratio,250,5,2,980});
       v.push_back({28,4,7,ratio,0,5,0,360});
       v.push_back({29,4,7,ratio,342,5,0,360});
       v.push_back({30,4,7,ratio,0,5,0,720});
       v.push_back({31,4,7,ratio,342,5,0,720});
       v.push_back({32,4,7,ratio,0,5,1,360});
       v.push_back({33,4,7,ratio,342,5,1,360});
       v.push_back({34,4,7,ratio,0,5,1,720});
       v.push_back({35,4,7,ratio,342,5,1,720});
       v.push_back({36,4,8,ratio,0,5,0,360});
       v.push_back({37,4,8,ratio,300,5,0,360});
       v.push_back({38,4,8,ratio,0,5,0,720});
       v.push_back({39,4,8,ratio,300,5,0,720});
       v.push_back({40,4,8,ratio,0,5,1,360});
       v.push_back({41,4,8,ratio,300,5,1,360});
       v.push_back({42,4,8,ratio,0,5,1,720});
       v.push_back({43,4,8,ratio,300,5,1,720});
       v.push_back({44,4,14,ratio,0,5,0,360});
       v.push_back({45,4,14,ratio,171,5,0,360});
       v.push_back({46,4,14,ratio,0,5,0,720});
       v.push_back({47,4,14,ratio,171,5,0,720});
       v.push_back({48,4,14,ratio,0,5,1,360});
       v.push_back({49,4,14,ratio,171,5,1,360});
       v.push_back({50,4,14,ratio,0,5,1,720});
       v.push_back({51,4,14,ratio,171,5,1,720});
    }
    return v;
}
void schedule(int*m,int k,int span,int seed){
    std::mt19937 gen(seed);
    for(int b=0;b<ST;b++){
       int* z=m+b*ROUTE;
       int n=std::min(span,k*6);int target=std::min(n,12+k+(b*3)%5);
       if(b==1)target=6;
       if(b==2)target=n;
       std::fill(z,z+384,k*6);std::fill(z+384,z+ROUTE,0);
       std::vector<int> keys(span);std::iota(keys.begin(),keys.end(),0);
       std::shuffle(keys.begin(),keys.end(),gen);keys.resize(target);std::sort(keys.begin(),keys.end());
       std::vector<int> index(target),slots(target);std::iota(index.begin(),index.end(),0);
       std::shuffle(index.begin(),index.end(),gen);
       for(int j=0;j<6*k;j++){
          int col=index[j%target];assert(slots[col]<8);z[col*8+slots[col]++]=j;
       }
       for(int j=0;j<target;j++)z[384+j]=keys[j];
       z[432]=target*8;
    }
}
void down(Api&api,Card&c,H*dst,int b,int m,int r,int arm){
    auto*ids=c.ids+b*ROUTE;
    auto*x=c.x+K*b*6*m;
    auto*s=c.shared+D*b*m;
    #define CALL22 x,c.w,c.sc,dst,c.temp,c.locks,ids,ids+384,ids+432,nullptr,m*6,D,K,1,1,c.s
    if(arm<2)C22(api.orig(CALL22));
    else if(arm<4)C22(api.group(CALL22));
    else{
       end22::Params p{(U*)s,(U*)c.local,c.events,c.generation,(U*)c.mapped[1].inputs[r],(U*)c.mapped[2].inputs[r],c.bad,2,0};
       C22(api.emit(x,c.w,c.sc54,dst,c.temp,c.locks,ids,ids+384,ids+432,nullptr,m*6,D,K,1,1,c.s,&p));
    }
    #undef CALL22
}
#include "column54.cuh"
}
int main(int argc,char**argv){
 if(argc!=6||!std::getenv("AUTHORIZED_IDLE_BENCHMARK")||atoi(argv[1])!=8)return 1;
 int phase=atoi(argv[2]),reps=atoi(argv[3]),seed=atoi(argv[4]);
 if(phase<0||phase>2||reps<1||reps>24||seed<=0)return 2;
 ffn22::run(phase,reps,seed);return 0;
}

