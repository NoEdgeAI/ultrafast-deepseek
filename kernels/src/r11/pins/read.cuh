#pragma once
#include <cuda_runtime.h>
#include <stdint.h>
// Read-only addresses from stable parameter storage. Lengths are bytes.
// The host descriptor is passed by value into each captured graph node.
struct WarmSpan { const uint8_t *address; int bytes; int pad; };
struct WarmList { WarmSpan span[8]; int count; int unused; };
static_assert(sizeof(WarmList)==136,"descriptor ABI");
static inline bool admissible(const WarmList&a){
    if(a.count<1||a.count>8||a.unused<0||a.unused>=a.count)return false;
    int total=0;
    for(int q=0;q<a.count;q++){
        const auto&p=a.span[q];
        if(!p.address||((uintptr_t)p.address&127)||p.bytes<128||p.bytes%128||p.bytes>24*1024*1024||p.pad)return false;
        total+=p.bytes;
    }
    return total<=40*1024*1024;
}
__device__ __forceinline__ unsigned hint16(const uint8_t *p,int mode){
    if(mode<=3){
        asm volatile("prefetch.global.L2 [%0];"::"l"(p):"memory");
    }else if(mode==4){
        asm volatile("prefetch.global.L2::evict_last [%0];"::"l"(p):"memory");
    }else if(mode==5){
        unsigned x;
        asm volatile("ld.global.cg.L2::128B.u32 %0,[%1];":"=r"(x):"l"(p):"memory");return x;
    }else if(mode==6){
        unsigned x;
        asm volatile("ld.global.cg.u32 %0,[%1];":"=r"(x):"l"(p):"memory");return x;
    }else{
        uint4 v;
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p):"memory");return v.x^v.y^v.z^v.w;
    }
    return 0;
}
__device__ __forceinline__ void warm16(const WarmList& a,int mode,int block,int blocks,bool extras) {
    __shared__ volatile unsigned used[256];
    unsigned witness=0;
    const int stride=mode==1?128:mode==2?64:mode==5?128:mode==7?16:32;
    int j=(block*blockDim.x+threadIdx.x)*stride;
    const int inc=blocks*blockDim.x*stride;
    // The cumulative index is a byte coordinate in a logical concatenation.
    // Every access lies in a single, 128-byte aligned tensor span.
    int nt=a.count-(extras?0:a.unused);
    #pragma unroll 1
    for(int q=0;q<nt;q++){
        const int length=a.span[q].bytes;
        const auto *p=a.span[q].address;
        #pragma unroll 1
        while(j<length){witness^=hint16(p+j,mode);j+=inc;}
        j-=length;
    }
    if(mode>=5)used[threadIdx.x]=witness;
}
