#pragma once
#include "read.cuh"
// Counts measure *whole experts* to warm. Attribute read-only offsets are
// derived exclusively from original tensor shapes verified by the caller.
struct ReadBook18 {
    const uint8_t* up;
    const uint8_t* dn;
    const int* order;
    const int* enabled;
    int count;
    int down;
};
static_assert(sizeof(ReadBook18)==40);
static inline bool valid18(const ReadBook18& k){
    return k.up && k.dn && k.order && k.enabled && !((uintptr_t(k.up)|uintptr_t(k.dn))&127u)
      && k.count>0 && k.count<=5 && k.down>=0 && k.down<=k.count;
}
__device__ __forceinline__ void history_read(const WarmList& list,int pos,int n,const ReadBook18& b){
    __shared__ volatile unsigned used18[256];
    unsigned x=0;
    const int stride=n*256*16;
    int j=(pos*256+threadIdx.x)*16;
    // First load the same gate, shared FFN projections, and two scale arrays.
    #pragma unroll 1
    for(int i=0;i<list.count-list.unused;i++){
        int end=list.span[i].bytes;
        auto p=list.span[i].address;
        #pragma unroll 1
        while(j<end){x^=hint16(p+j,7);j+=stride;}
        j-=end;
    }
    #pragma unroll 1
    for(int slot=0;slot<b.count;slot++){
        const unsigned saved=unsigned(b.order[slot]);
        const unsigned e=saved<384u?saved:0u;
        const auto* p=b.up+e*1638400u;
        #pragma unroll 1
        while(j<1638400){x^=hint16(p+j,7);j+=stride;}
        j-=1638400;
        if(slot<b.down){
            const auto* q=b.dn+e*819200u;
            // The final 32 zero columns are skipped in the real down kernel.
            #pragma unroll 1
            while(j<737280){x^=hint16(q+j,7);j+=stride;}
            j-=737280;
        }
    }
    used18[threadIdx.x]=x;
}
