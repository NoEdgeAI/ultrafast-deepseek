#include <cuda_runtime.h>
#include <cstdint>
using U=unsigned long long;
struct Span {const uint4* base; int count; int zero;};
struct Window {Span v[36];int n;int pad;};
static_assert(sizeof(Window)==584);
__device__ __forceinline__ U now18(){
    U t;
    asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));
    return t;
}
__device__ __forceinline__ unsigned take18(const uint4*p){
    uint4 a;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w):"l"(p):"memory");
    return a.x^a.y^a.z^a.w;
}
template<int BURST>
__global__ void hot18(Window w, int hold){
    // This provides a finite approximation to the time available from a
    // concurrent reduction. It never reads a peer, CPU mapping or service.
    int sync=hold>0?3:0;
    if(blockIdx.x<sync){
        if(threadIdx.x==0){
            auto begin=now18();
            while(now18()-begin<static_cast<U>(hold))__nanosleep(64);
        }
        return;
    }
    __shared__ volatile unsigned observed[256];
    int h=(blockIdx.x-sync)*blockDim.x+threadIdx.x;
    int width=(gridDim.x-sync)*blockDim.x;
    unsigned x=0;
    #pragma unroll 1
    for(int j=0;j<w.n;j++){
        int n=w.v[j].count;
        const auto*p=w.v[j].base;
        #pragma unroll 1
        while(h<n){
            #pragma unroll
            for(int k=0;k<BURST;k++){
                int z=h+k*width;
                if(z<n)x^=take18(p+z);
            }
            h+=BURST*width;
        }
        if(BURST>1){
            // Each span starts a separate interleaved group of threads.
            h=(blockIdx.x-sync)*blockDim.x+threadIdx.x;
        }else h-=n;
    }
    observed[threadIdx.x]=x;
}
extern "C" int window18(const Window*w,int hold,int blocks,int boost,cudaStream_t st){
    if(!w||w->n<1||w->n>36||w->pad||blocks<16||blocks>256||hold<0||hold>60000)return -1;
    int n=0;
    for(int i=0;i<w->n;i++){
        auto v=w->v[i];
        if(!v.base||uintptr_t(v.base)%16||v.zero||v.count<=0||v.count>1048576)return -3;
        n+=v.count;
    }
    if(n>(1<<21))return -4;
    int total=blocks+(hold?3:0);
    if(boost==1)hot18<1><<<total,256,0,st>>>(*w,hold);
    else if(boost==2)hot18<2><<<total,256,0,st>>>(*w,hold);
    else return -5;
    return int(cudaPeekAtLastError());
}
