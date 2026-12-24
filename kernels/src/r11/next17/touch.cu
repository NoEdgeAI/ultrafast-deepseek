// Prefetch immutable projection tensors. No writes to parameters or activations.
#include <cuda_runtime.h>
#include <stdint.h>
using U=unsigned;
__device__ __forceinline__ uint4 read_cached(const uint4*p){
    uint4 z;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(z.x),"=r"(z.y),"=r"(z.z),"=r"(z.w):"l"(p):"memory");
    return z;
}
template<int BURST>
__global__ void touch(const uint4*__restrict__ x,const uint4*__restrict__ y,int h,int k,const U* mask,int bit){
    if(mask&&((*mask)&bit)==0)return;
    __shared__ volatile U trace[256];
    U v=0;
    int j=threadIdx.x+blockIdx.x*blockDim.x;
    int stride=gridDim.x*blockDim.x;
    #pragma unroll 1
    while(j<h+k){
        #pragma unroll
        for(int t=0;t<BURST;t++){
            int i=j+t*stride;
            if(i>=h+k)break;
            uint4 a=read_cached(i<h?x+i:y+(i-h));
            v^=a.x^a.y^a.z^a.w;
        }
        j+=stride*BURST;
    }
    trace[threadIdx.x]=v;
}
extern "C" int touch17(const uint4*a,const uint4*b,int n,int m,const U*flag,int bit,int blocks,int burst,cudaStream_t st){
    if(n<0||m<0||m>(16<<20)||n>(16<<20)||(n|m)%16||(!a&&n)||(!b&&m)||n+m==0||
       blocks<8||blocks>512||(uintptr_t(a)&15)||(uintptr_t(b)&15)||bit<1||bit>15)return -1;
    #define TRY(P) case P:touch<P><<<blocks,256,0,st>>>(a,b,n/16,m/16,flag,bit);break
    switch(burst){TRY(1);TRY(2);TRY(4);default:return -2;}
    #undef TRY
    return int(cudaPeekAtLastError());
}
