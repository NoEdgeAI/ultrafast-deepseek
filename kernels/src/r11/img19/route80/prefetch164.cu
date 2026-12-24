// R155 small W1 maps the ninth physical stripe to a copy carried
// by stripe four. Skip just that repeated read when warming the cache.
// All MMA and residual paths keep their normal access pattern.
#include <cuda_runtime.h>
#include <stdint.h>
using C=uint8_t;
using U=uint32_t;
__device__ __forceinline__ unsigned hint164(const C*p){
    U a,b,c,d;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(a),"=r"(b),"=r"(c),"=r"(d):"l"(p):"memory");
    return a^b^c^d;
}
template<int Layout>__global__ void load164(const C*up,const C*dn,const int*order,
         const int*enabled,int bit,int start,int num,int read_down){
    if(!(*enabled&bit))return;
    int t=threadIdx.x;
    U state=0;
    constexpr int length=1474560;
    constexpr int skip=737280;
    const int step=gridDim.x*blockDim.x*16;
    int pos=(blockIdx.x*blockDim.x+t)*16;
    #pragma unroll 1
    for(int j=0;j<num;j++){
        int selected=(Layout&2)?num-1-j:j;
        unsigned e=unsigned(order[start+selected]);
        if(e>=384u)continue;
        const C*a=up+e*1638400u;
        #pragma unroll 1
        while(pos<length){
           // Every warp accesses 512 contiguous bytes of the original
           // 5120-byte group. Physical stripes 0..8 are retained.
           unsigned p=unsigned(pos);
           U idx=p+(p/4608u)*512u;
           state^=hint164(a+idx);pos+=step;
        }
        pos-=length;
        if(read_down&&!(Layout&1)){
            const C*b=dn+e*819200u;
            #pragma unroll 1
            while(pos<skip){state^=hint164(b+pos);pos+=step;}
            pos-=skip;
        }
    }
    if(read_down&&(Layout&1)){
        #pragma unroll 1
        for(int j=0;j<num;j++){
            unsigned e=unsigned(order[start+j]);if(e>=384u)continue;
            const C*b=dn+e*819200u;
            #pragma unroll 1
            while(pos<skip){state^=hint164(b+pos);pos+=step;}
            pos-=skip;
        }
    }
    __shared__ volatile U used[256];used[t]=state;
}
extern "C" int read164(const C*up,const C*down,const int*order,const int*gate,int start,int count,int style,int ncta,int layout,cudaStream_t st){
    if(!up||!down||!order||!gate||start<5||count<=0||start+count>16||
       (style!=0&&style!=1)||ncta<16||ncta>128||layout<0||layout>3||
       ((uintptr_t(up)|uintptr_t(down))&127u)||((uintptr_t(order)|uintptr_t(gate))&3u))return -16;
    #define TEST(L) case L: load164<L><<<ncta,256,0,st>>>(up,down,order,gate,1,start,count,style);break;
    switch(layout){TEST(0) TEST(1) TEST(2) TEST(3)}
    #undef TEST
    return int(cudaPeekAtLastError());
}
