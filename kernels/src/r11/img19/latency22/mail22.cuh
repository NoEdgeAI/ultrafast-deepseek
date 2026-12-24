#pragma once
// Each tile and sender has its own slot in the receiving GPU's small
// VMM window. All words are naturally aligned 64-bit stores. Out-of-range
// BF16 values keep their upper byte in a separately matched full epoch.
// No full-heap peer mapping, no relaxed target math, no polling of remote
// memory in the intended placement. Different widths never share state.
#include "push22.cuh"
#include "ticket22.cuh"
namespace mail22 {
using sweep22::delay;
using sweep22::Strategy;
using direct22::View;
constexpr int BASE=8192;
static_assert(WIDTH==2*BASE*sizeof(U));
template<int N,int Policy>
__global__ void scatter(const U*__restrict__ x,U*__restrict__ y,View space,
                         unsigned*counter,int rank,int n,int skew,int warm,int late,int factor){
 int i=blockIdx.x,t=threadIdx.x,T=blockDim.x,tiles=gridDim.x;
 U* seq=(U*)counter;
 U step=seq[i]+1;
 Region*mine=space.p[rank];Word*err=mine->fault+rank;
 if(step>=(1ULL<<56)){if(!t)announce(err,step);return;}
 const unsigned id=unsigned((step-1)%127)+1;
 U stamp=ticket22::stamp(id);
 int first=16*(n/16*i/tiles),last=16*(n/16*(i+1)/tiles);
 int len=(last-first)/16,den=leg(N,factor,N);
 // An owner can receive at most half of a stripe, even with two ranks.
 // ceil(640/tiles)/2 rounded up to 16-word segments, <= 5,376 total.
 int base=i*((((640+tiles-1)/tiles)+1)/2*16);
 int start[N+1];
 #pragma unroll
 for(int j=0;j<=N;j++)start[j]=first+16*(len*leg(j,factor,N)/den);
 int lo=start[rank],hi=start[rank+1];
 auto out=[] __device__ (Region*p){return (U*)p->output;};
 __syncthreads();
 if(!t){seq[i]=step;delay(skew*i);}
 __syncthreads();
 for(int v=first+t;v<last-hi+lo;v+=T){
    int k=v<lo?v:v+hi-lo;
    int dest=0;
    #pragma unroll
    for(int j=1;j<N;j++)dest+=k>=start[j];
    U*place=(U*)space.p[dest]->inputs[rank]+base+(k-start[dest]);
    ticket22::write(place,place+BASE,x[k],stamp,step);
 }
 __syncthreads();
 if(!t && warm)delay(warm);
 if constexpr(Policy&1)if(t<N&&t!=rank)
    ticket22::poll((U*)mine->inputs[t]+base+hi-lo-1,id,err);
 __syncthreads();
 for(int k=lo+t;k<hi;k+=T){
    U value[N];unsigned again=0;
    int off=base+k-lo;
    #pragma unroll
    for(int j=0;j<N;j++){
       if(j==rank){value[j]=x[k];continue;}
       value[j]=sweep22::load((U*)mine->inputs[j]+off);
       again|=(!ticket22::fresh(value[j],id))<<j;
    }
    U since=clock64();
    while(again){
       if(clock64()-since>1500000000ULL){announce(err,step);break;}
       __nanosleep(42);
       #pragma unroll
       for(int j=0;j<N;j++)if(again&(1u<<j)){
         value[j]=sweep22::load((U*)mine->inputs[j]+off);
         if(ticket22::fresh(value[j],id))again&=~(1u<<j);
       }
    }
    #pragma unroll
    for(int j=0;j<N;j++)if(j!=rank)
        value[j]=ticket22::decoded(value[j],(U*)mine->inputs[j]+BASE+off,step,err);
    U sum=ticket22::fsum<N>(value);y[k]=sum;
    #pragma unroll
    for(int j=0;j<N;j++)if(j!=rank){
       // The local-input row on each owner is unused and holds output escapes.
       ticket22::write(out(space.p[j])+k,(U*)space.p[j]->inputs[j]+k,sum,stamp,step);
    }
 }
 __syncthreads();
 if(!t && late)delay(late);
 if constexpr(Policy&2)if(t<N&&t!=rank)
     ticket22::poll(out(mine)+start[t+1]-1,id,err);
 __syncthreads();
 for(int v=first+t;v<last-hi+lo;v+=T){
    int k=v<lo?v:v+hi-lo;
    U a=ticket22::poll(out(mine)+k,id,err);
    y[k]=ticket22::decoded(a,(U*)mine->inputs[rank]+k,step,err);
 }
}
template<int N>static inline int run(Strategy cfg,const void*x,void*dst,Region*h,void*host,View view,unsigned*q,
    int rank,int rows,cudaStream_t s){
 if(!cfg.key||cfg.style<4)return direct22::run<N>(cfg,x,dst,h,host,view,q,rank,rows,s);
 if(rows<4||rows>8||rank<0||rank>=N||cfg.tiles<1||cfg.tiles>16||cfg.threads<64||cfg.threads>512||cfg.weight<1||cfg.weight>2)return -1;
 if((rows*80/cfg.tiles)<(N==8?N+2*(cfg.weight-1):N))return -2;
 #define SIGNAL22(S) case (S+4):scatter<N,S><<<cfg.tiles,cfg.threads,0,s>>>((const U*)x,(U*)dst,view,q,rank,rows*1280,cfg.skew,cfg.initial,cfg.drain,cfg.weight);break
 switch(cfg.style){SIGNAL22(0);SIGNAL22(1);SIGNAL22(2);SIGNAL22(3);default:return -3;}
 #undef SIGNAL22
 return int(cudaPeekAtLastError());
}
}

