// Optional L2 hints for immutable checkpoint weights. No user data, writes
// to model state, cache control policy changes or device-wide settings.
#include <cuda_runtime.h>
#include <stdint.h>
namespace warm91 {
using C=unsigned char; using U=unsigned;
template<int Op>__device__ __forceinline__ U fetch(const C*p){
    U v=0;
    if constexpr(Op==0)asm volatile("prefetch.global.L2 [%0];"::"l"(p):"memory");
    if constexpr(Op==1)asm volatile("prefetch.global.L2::evict_last [%0];"::"l"(p):"memory");
    if constexpr(Op==2)asm volatile("ld.global.cg.u32 %0,[%1];":"=r"(v):"l"(p):"memory");
    if constexpr(Op==3)asm volatile("ld.global.cg.L2::64B.u32 %0,[%1];":"=r"(v):"l"(p):"memory");
    if constexpr(Op==4)asm volatile("ld.global.cg.L2::128B.u32 %0,[%1];":"=r"(v):"l"(p):"memory");
    if constexpr(Op==5)asm volatile("ld.global.cg.L2::256B.u32 %0,[%1];":"=r"(v):"l"(p):"memory");
    if constexpr(Op==6){
        U a,b,c,d;
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(a),"=r"(b),"=r"(c),"=r"(d):"l"(p):"memory");
        v=a^b^c^d;
    }
    return v;
}
template<int O,int STEP,bool routed>
__global__ void ready(const C* __restrict__ x,const C* __restrict__ y,const int*__restrict__ active,
           const int*__restrict__ order,int n,int m,int start,int count){
    if(!(*active&1))return;
    const int advance=gridDim.x*blockDim.x*STEP;
    int offset=(blockIdx.x*blockDim.x+threadIdx.x)*STEP;
    U check=0u;
    #pragma unroll 1
    for(int k=0;k<count;k++){
        U expert=0;
        if constexpr(routed){expert=order[k+start];if(expert>=384u)continue;}
        const C*a=x,*b=y;
        if constexpr(routed){a+=expert*1638400u;b+=expert*819200u;}
        #pragma unroll 1
        while(offset<n){check^=fetch<O>(a+offset);offset+=advance;}
        offset-=n;
        #pragma unroll 1
        while(offset<m){check^=fetch<O>(b+offset);offset+=advance;}
        offset-=m;
    }
    if constexpr(O>=2){
        __shared__ volatile U sink[256];
        sink[threadIdx.x]=check;
    }
}
template<bool R>
int launch(const C*x,const C*y,const int*active,const int*order,int n,int m,
           int start,int count,int code,int blocks,cudaStream_t st){
    if(!active||(!x&&n)||(!y&&m)||n<0||m<0||n>(16<<20)||m>(16<<20)||n+m<=0||
        ((n|m|uintptr_t(x)|uintptr_t(y))&255u)||(uintptr_t(active)&3)||blocks<4||blocks>128)return -11;
    if constexpr(R)if(!order||(uintptr_t(order)&3)||n!=1638400||m!=737280||start<4||start>5||count<1||count>12||start+count>16)return -12;
    if constexpr(!R)if(order||start||count!=1)return -13;
    #define GO(c,o,step) case c:ready<o,step,R><<<blocks,256,0,st>>>(x,y,active,order,n,m,start,count);break
    switch(code){
      GO(1,0,32); GO(2,0,64); GO(3,0,128); GO(4,1,32); GO(5,1,64);
      GO(6,1,128); GO(7,2,32); GO(8,3,64); GO(9,4,128); GO(10,5,256); GO(11,6,32);
      default:return -14;
    }
    #undef GO
    return cudaPeekAtLastError();
}
}
extern "C" int stage91(const unsigned char*x,const unsigned char*y,const int*active,const int*order,
          int n,int m,int start,int count,int code,int blocks,cudaStream_t stream){
    if(order)return warm91::launch<true>(x,y,active,order,n,m,start,count,code,blocks,stream);
    return warm91::launch<false>(x,y,active,order,n,m,start,count,code,blocks,stream);
}
