#include "wave.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
using U=unsigned long long;
using Vec=uint4;
__device__ inline void announce(Word* p,U v) {
    asm volatile("st.release.sys.global.u64 [%1], %0;"::"l"(v),"l"(p):"memory");
}
__device__ inline U check(Word* p){
    U v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];":"=l"(v):"l"(p):"memory");
    return v;
}
__device__ __forceinline__ bool arrive(Word* cell,U value,Word* fail){
    U start=clock64();
    while(check(cell)!=value){
        if(clock64()-start>5000000000ULL){announce(fail,value);return false;}
        __nanosleep(64);
    }
    return true;
}
// Producer CTAs publish independent contiguous slices. Input and output
// pages are safe to reuse: all arrivals for call k precede the CPU writes,
// and each GPU has finished all reads of k-1 before publishing k.
__global__ void pipes(const Vec* __restrict__ x,Vec* __restrict__ y,Region* h,
               unsigned* seq,int rank,int size,Plan p) {
    const int t=threadIdx.x,nt=blockDim.x,b=blockIdx.x;
    unsigned g=seq[b]+1;
    __syncthreads();
    if(t==0)seq[b]=g;
    U ticket=U(g)<<32|size;
    int j=(p.send>0?p.send:1);
    if(b<j){
        if(p.send){
            int lo=4*((size/64)*b/j),hi=4*((size/64)*(b+1)/j);
            Vec* dst=(Vec*)h->inputs[rank];
            for(int k=lo+t;k<hi;k+=nt)dst[k]=x[k];
            __syncthreads();
        }
        if(t==0)announce(&h->enter[b][rank],ticket);
        return;
    }
    int lane=b-j;
    int low=lane*p.nw/p.recv,high=(lane+1)*p.nw/p.recv;
    if((p.tuning&4) && t<high-low){__nanosleep(800);}
    if(t<high-low)arrive(&h->exit[low+t],ticket,&h->fault[rank]);
    __syncthreads();
    auto* src=(Vec*)h->output;
    int lo=4*((size/64)*low/p.nw), hi=4*((size/64)*high/p.nw);
    for(int k=lo+t;k<hi;k+=nt)y[k]=src[k];
}
__device__ inline int leg(int r,int mult,int n){
    return n==8?r+(r>0?mult-1:0)+(r>6?mult-1:0):r;
}
template<int N>
__device__ __forceinline__ Vec reduce_all(const Vec* input,Region *h,int rank,int i){
    Vec x[N];
    #pragma unroll
    for (int j=0;j<N;j++){
        x[j]=j==rank?input[i]:((const Vec*)h->inputs[j])[i];
    }
    Vec v;
    #pragma unroll
    for(int k=0;k<8;k++){
        float sum=0;
        #pragma unroll
        for(int j=0;j<N;j++)sum+=__bfloat162float(((__nv_bfloat16*)&x[j])[k]);
        ((__nv_bfloat16*)&v)[k]=__float2bfloat16_rn(sum);
    }
    return v;
}
template<int N,bool Copy>
__global__ void distributed(const Vec* __restrict__ x,Vec* __restrict__ out,Region* h,
                  unsigned* seq,int rank,int len,int mult,int flags) {
    int t=threadIdx.x,b=blockIdx.x,nb=gridDim.x,nt=blockDim.x;
    int begin=len*b/nb,end=len*(b+1)/nb;
    int scale=leg(N,mult,N);
    int lo=begin+leg(rank,mult,N)*(end-begin)/scale;
    int hi=begin+leg(rank+1,mult,N)*(end-begin)/scale;
    unsigned g=seq[b]+1;
    U val=(U(g)<<32)|len;
    int stripe=2*b;
    Vec* final=(Vec*)h->output;
    if constexpr(!Copy){
        Vec* dst=(Vec*)h->inputs[rank];
        // Pack only consumed entries into the mapped pages.
        for(int k=t+begin;k<end-(hi-lo);k+=nt){
            int loc=k<lo?k:k+hi-lo;
            dst[loc]=x[loc];
        }
    }
    __syncthreads();
    if(t==0){
        seq[b]=g;
        announce(&h->enter[stripe][rank],val);
    }
    if(t<N&&t!=rank)arrive(&h->enter[stripe][t],val,&h->fault[rank]);
    __syncthreads();
    for(int k=t+lo;k<hi;k+=nt) {
        auto v=reduce_all<N>(x,h,rank,k);
        final[k]=v;
        out[k]=v;
    }
    __syncthreads();
    if(t==0)announce(&h->enter[stripe+1][rank],val);
    if(t<N&&t!=rank)arrive(&h->enter[stripe+1][t],val,&h->fault[rank]);
    __syncthreads();
    if(flags==0){
        for(int k=t+begin;k<end-(hi-lo);k+=nt){
            int loc=k<lo?k:k+hi-lo;
            out[loc]=final[loc];
        }
    }else{
        for(int k=t+begin;k<lo;k+=nt)out[k]=final[k];
        for(int k=t+hi;k<end;k+=nt)out[k]=final[k];
    }
}
extern "C" int wave_run(const void* in,void* result,void* dev,void* host,void* ticks,
            int rank,int size,cudaStream_t sm,Plan p) {
    if(size%64||size>WIDTH||size<=0||(p.nr!=8&&p.nr!=2)||p.threads>1024||rank<0||rank>=p.nr)return -1;
    auto *x=(const Vec*)in;
    auto* y=(Vec*)result;
    auto* h=(Region*)dev;
    auto* seq=(unsigned*)ticks;
    if(p.send==0){
        auto err=cudaMemcpyAsync(((Region*)host)->inputs[rank],in,size,cudaMemcpyDeviceToHost,sm);
        if(err)return int(err);
    }
    if(p.algorithm==0){
        if(p.nw<1||p.nw>MT||p.recv<1||p.recv>p.nw||p.send>p.nw)return -2;
        int blocks=(p.send>0?p.send:1)+p.recv;
        pipes<<<blocks,p.threads,0,sm>>>(x,y,h,seq,rank,size,p);
    }else{
        if(p.recv<1||p.recv>MT/2||p.algorithm>6)return -2;
        #define A(N,D) distributed<N,D><<<p.recv,p.threads,0,sm>>>(x,y,h,seq,rank,size/16,p.algorithm,p.tuning)
        if(p.nr==8){
            if(p.send==0){A(8,true);}else{A(8,false);}
        }else{
            if(p.send==0){A(2,true);}else{A(2,false);}
        }
        #undef A
    }
    return int(cudaPeekAtLastError());
}

extern "C" int wave_size(){return int(sizeof(Region));}
extern "C" int wave_input(){return int(offsetof(Region,inputs));}
extern "C" int wave_output(){return int(offsetof(Region,output));}
extern "C" int wave_fault(){return int(offsetof(Region,fault));}
