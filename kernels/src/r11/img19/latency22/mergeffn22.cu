// A separate bounded device test. Engine input data are synthetic and the
// installed K4 libraries are opened read-only. Several expert counts and
// groupings share each captured graph. All output words go to the oracle.
#include "combined.cuh"
#include "../experts22/finishmoe22.cuh"
#include <numeric>
#include <algorithm>
#include <random>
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
struct Card{
  cudaStream_t s;
  cudaGraph_t graph;cudaGraphExec_t launch;
  H *x,*shared,*base,*raw,*local,*output,*expected;
  int *ids,*locks,*flag;
  unsigned char *w,*sc,*bank;float*temp;
  unsigned *bad,*events,*seq;
  U *generation,*epoch,*clk;
  Region*mapped;
};
struct Api{
 using original=int(*)(const void*,const void*,const void*,void*,void*,int*,const int*,const int*,const int*,const float*,int,int,int,int,int,cudaStream_t);
 using notify=int(*)(const void*,const void*,const void*,void*,void*,int*,const int*,const int*,const int*,const float*,int,int,int,int,int,cudaStream_t,const end22::Params*);
 using oldreduce=int(*)(const Vec*,const Vec*,Vec*,Region*,unsigned*,int,int,cudaStream_t,Plan,int,const WarmList*,int,int,const int*);
 original orig,group;notify emit;oldreduce legacy;
 static void*symbol(const char*file,const char*name){
     void*h=dlopen(file,RTLD_NOW|RTLD_LOCAL);if(!h){fprintf(stderr,"load %s %s\n",file,dlerror());std::exit(5);}
     void* op=dlsym(h,name);if(!op)std::exit(9);return op;
 }
 Api(){
    orig=(original)symbol("../../../vr18vk4/vllm/model_executor/layers/fused_moe/experts/libshort.so","gemm");
    group=(original)symbol("../experts22/libdown22.so","down22");
    emit=(notify)symbol("../experts22/libenddown22.so","enddown22");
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
struct Option{int slot,mode,bands,ratio,gap;};
std::vector<Option> options(int phase){
    // 0 legacy, 1 new reduction, 2 re-tiled projection, 3 both, 4+ column sends.
    std::vector<Option> v{{0,0,0,0,0},{1,1,0,0,0},{2,2,0,0,0},{3,3,0,0,0}};
    int index=4;
    for(int k:{2,4,6,8}){
       if(!phase&&k!=4&&k!=8)continue;
       for(int wt:{1,2}){
          v.push_back({index++,4,k,wt,0});
          if(phase)v.push_back({index++,4,k,wt,2000/k});
       }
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
       C22(api.emit(CALL22,&p));
    }
    #undef CALL22
}
#include "mergework22.cuh"
}
int main(int argc,char**argv){
 if(argc!=6||!std::getenv("AUTHORIZED_IDLE_BENCHMARK")||atoi(argv[1])!=8)return 1;
 int phase=atoi(argv[2]),reps=atoi(argv[3]),seed=atoi(argv[4]);
 if(phase<0||phase>2||reps<1||reps>24||seed<=0)return 2;
 ffn22::run(phase,reps,seed);return 0;
}

