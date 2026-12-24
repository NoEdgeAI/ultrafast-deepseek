#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

// Every entry is an expert number, never an address. The layout is private
// to the graph and does not replace the actual router output or weights.
struct RouteBook18 {
    int* counts;
    int* order;
    const int* prior;
    const int* enabled;
    int decay;
    int amount;
};
static_assert(sizeof(RouteBook18)==40,"descriptor ABI");
__device__ __forceinline__ void update_history18(const int* ids,int n,RouteBook18 b){
    if(!(*b.enabled))return;
    const int t=threadIdx.x;
    __shared__ unsigned frequency[384];
    __shared__ unsigned nodes[4];
    for(int e=t;e<384;e+=blockDim.x)frequency[e]=0;
    __syncthreads();
    if(t<n){
        const unsigned e=ids[t];
        if(e<384u)atomicAdd(frequency+e,1u);
    }
    __syncthreads();
    if(t<128){
        unsigned v[3];
        #pragma unroll
        for(int j=0;j<3;j++){
            int e=t+128*j;
            unsigned h=(unsigned(b.decay)*unsigned(b.counts[e])>>2)+8u*frequency[e];
            b.counts[e]=h;
            unsigned score=unsigned(b.prior[e])+h*unsigned(b.amount);
            // For ties prefer the smaller original expert index.
            v[j]=(score<<9)|(383-e);
        }
        #pragma unroll
        for(int j=0;j<5;j++){
            unsigned best=__reduce_max_sync(0xffffffffu,max(v[0],max(v[1],v[2])));
            if(!(t&31))nodes[t/32]=best;
            // There are exactly 128 participants. They occupy the four
            // complete first warps, regardless of the grouping CTA size.
            asm volatile("bar.sync 1, 128;":::"memory");
            unsigned top=max(max(nodes[0],nodes[1]),max(nodes[2],nodes[3]));
            asm volatile("bar.sync 1, 128;":::"memory");
            if(!t)b.order[j]=383-int(top&511u);
            #pragma unroll
            for(int a=0;a<3;a++)if(v[a]==top)v[a]=0;
        }
    }
}
