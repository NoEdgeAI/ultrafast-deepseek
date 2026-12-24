// Dedicated read/write windows for explicit peer transfers. The identical
// algorithm also has a mapped-host mode for exercising all ordering paths
// without requiring cross-GPU memory support. One writer per peer slot.
// A rank cannot issue generation k+1 until it read every output from k.
// Likewise the owner cannot overwrite an output until it has consumed the
// new input at that destination. All epochs use separate call streams.
#pragma once
#include "stream22.cuh"
namespace direct22 {
using sweep22::Strategy;
using sweep22::delay;
struct View {Region *p[8];};
static_assert(sizeof(View)==8*sizeof(void*));
template<int N>
__device__ __forceinline__ Vec combine(const Vec(&x)[N]){
 Vec v;
 #pragma unroll
 for(int j=0;j<8;j++){
    float sum=0;
    #pragma unroll
    for(int r=0;r<N;r++)sum=__fadd_rn(sum,__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&x[r])[j]));
    reinterpret_cast<__nv_bfloat16*>(&v)[j]=__float2bfloat16_rn(sum);
 }
 return v;
}
template<int N,int Push>
__global__ void exchange(const Vec*__restrict__ x,Vec*__restrict__ y,View view,
                          unsigned*seq,int rank,int n,int skew,int lead,int wait,int factor){
 int t=threadIdx.x,i=blockIdx.x,T=blockDim.x,nt=gridDim.x;
 int first=8*((n/8)*i/nt),last=8*((n/8)*(i+1)/nt);
 int q=(last-first)/8,den=leg(N,factor,N);
 int lo=first+8*(q*leg(rank,factor,N)/den);
 int hi=first+8*(q*leg(rank+1,factor,N)/den);
 unsigned id=seq[i]+1;
 U ticket=(U(id)<<32)|n;
 auto*mine=view.p[rank];
 int begin[N+1];
 #pragma unroll
 for(int r=0;r<=N;r++)begin[r]=first+8*(q*leg(r,factor,N)/den);
 __syncthreads();
 if(!t){seq[i]=id;delay(skew*i);}
 __syncthreads();
 if constexpr(Push&1){
    // Every input word is sent exactly once, directly into the receiver's
    // own slot. All owners consume contributions in ascending rank order.
    for(int j=first+t;j<last-hi+lo;j+=T){
        const int k=j<lo?j:j+hi-lo;
        int r=0;
        #pragma unroll
        for(int a=1;a<N;a++)r+=k>=begin[a];
        reinterpret_cast<Vec*>(view.p[r]->inputs[rank])[k]=x[k];
    }
 }else{
    Vec *own=reinterpret_cast<Vec*>(mine->inputs[rank]);
    for(int j=first+t;j<last-hi+lo;j+=T){
        const int k=j<lo?j:j+hi-lo;own[k]=x[k];
    }
 }
 __syncthreads();
 if(t<N&&t!=rank)announce(&view.p[t]->enter[i*2][rank],ticket);
 if(!t&&lead)delay(lead);
 if(t<N&&t!=rank)arrive(&mine->enter[i*2][t],ticket,mine->fault+rank);
 __syncthreads();
 for(int k=lo+t;k<hi;k+=T){
    Vec parts[N];
    #pragma unroll
    for(int r=0;r<N;r++){
        auto src=(Push&1)?mine:view.p[r];
        parts[r]=r==rank?x[k]:reinterpret_cast<const Vec*>(src->inputs[r])[k];
    }
    Vec merged=combine<N>(parts);y[k]=merged;
    if constexpr(Push&2){
        #pragma unroll
        for(int r=0;r<N;r++)if(r!=rank)reinterpret_cast<Vec*>(view.p[r]->output)[k]=merged;
    }else reinterpret_cast<Vec*>(mine->output)[k]=merged;
 }
 __syncthreads();
 if(t<N&&t!=rank)announce(&view.p[t]->enter[i*2+1][rank],ticket);
 if(!t&&wait)delay(wait);
 if(t<N&&t!=rank)arrive(&mine->enter[i*2+1][t],ticket,mine->fault+rank);
 __syncthreads();
 for(int j=first+t;j<last-hi+lo;j+=T){
    const int k=j<lo?j:j+hi-lo;
    if constexpr(Push&2)y[k]=reinterpret_cast<Vec*>(mine->output)[k];
    else{
       int r=0;
       #pragma unroll
       for(int a=1;a<N;a++)r+=k>=begin[a];
       y[k]=reinterpret_cast<Vec*>(view.p[r]->output)[k];
    }
 }
}
template<int N>static inline int run(Strategy cfg,const void*x,void*dst,Region*h,void*host,View view,unsigned*q,
    int rank,int rows,cudaStream_t s){
 if(rows<4||rows>8||rank<0||rank>=N)return -1;
 if(!cfg.key)return sweep22::run<N>(cfg,x,dst,h,host,q,rank,rows,s);
 if(cfg.tiles<1||cfg.tiles>16||cfg.threads<64||cfg.threads>512||cfg.weight<1||cfg.weight>2)return -2;
 #define DP22(S) case S: exchange<N,S><<<cfg.tiles,cfg.threads,0,s>>>((const Vec*)x,(Vec*)dst,view,q,rank,rows*640,cfg.skew,cfg.initial,cfg.drain,cfg.weight);break
 switch(cfg.style){DP22(0);DP22(1);DP22(2);DP22(3);default:return -3;}
 #undef DP22
 return int(cudaPeekAtLastError());
}
}
