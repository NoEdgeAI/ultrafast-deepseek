#pragma once
// Per-destination row: 384 previous expert indices, packed into three
// planes. Only changes the expert prefetch order used by the following
// layer. The genuine router, permuted tokens, GEMMs and reductions are
// never permitted to read a predicted order as the actual route.
#include "history26.cuh"
struct Prior24 {
   const unsigned* coeff;
   const int* offset;
   const int* count;
   const int* prior;
   int* target;
   const int* choice;
   int first; // whether the source layer is zero
   int last;
};
static_assert(sizeof(Prior24)==56);
__device__ __forceinline__ void choose24(int *dst,int a,int b,int c){
    __shared__ unsigned panel[4];
    unsigned t=threadIdx.x;
    unsigned v[3]={((unsigned(a+1048576))<<9)|(383-t),
                    ((unsigned(b+1048576))<<9)|(255-t),
                    ((unsigned(c+1048576))<<9)|(127-t)};
    #pragma unroll
    for(int k=0;k<8;k++){
       unsigned best=__reduce_max_sync(0xffffffffu,max(v[0],max(v[1],v[2])));
       if(!(t&31))panel[t>>5]=best;
       asm volatile("bar.sync 1, 128;":::"memory");
       unsigned value=max(max(panel[0],panel[1]),max(panel[2],panel[3]));
       asm volatile("bar.sync 1, 128;":::"memory");
       if(!t)dst[k]=383-int(value&511);
       #pragma unroll
       for(int j=0;j<3;j++)if(v[j]==value)v[j]=0;
    }
}
// Preserve update_history18's full arithmetic. When online, the current
// ranking has already been consumed; layer zero still needs its new rank
// for the first call in the next block.
__device__ __forceinline__ void bump24(const int*ids,int n,RouteBook18 b,Prior24 p){
    if(!*b.enabled)return;
    if(p.first||!*p.choice){update_history18(ids,n,b);return;}
    int t=threadIdx.x;
    __shared__ unsigned cnt[384];
    for(int e=t;e<384;e+=blockDim.x)cnt[e]=0;
    __syncthreads();
    if(t<n){
        unsigned e=ids[t];
        if(e<384)atomicAdd(cnt+e,1u);
    }
    __syncthreads();
    for(int e=t;e<384;e+=blockDim.x)
        b.counts[e]=(unsigned(b.decay)*unsigned(b.counts[e])>>2)+8u*cnt[e];
}
template<int SPLIT>
__device__ __forceinline__ void predict24(const int* r,int n,RouteBook18 b,Prior24 p){
    if(p.last||!*b.enabled||!*p.choice)return;
    int t=threadIdx.x,u=t&127,beg=SPLIT==1?0:((t>>7)*(n/2));
    int stop=SPLIT==1?n:beg+n/2;
    if constexpr(SPLIT==1)if(t>=128)return;
    int counts[3],bias[3],other[3];
    #pragma unroll
    for(int j=0;j<3;j++){
        int e=u+128*j;
        counts[j]=p.count[e];bias[j]=p.offset[e];other[j]=p.prior[e];
    }
    int a=0,c=0,d=0;
    // Buffer enough outstanding global loads to cover L2 hit and miss.
    #pragma unroll 2
    for(int q=beg;q<stop;q+=12){
        unsigned values[12];
        #pragma unroll
        for(int j=0;j<12;j++){
            int i=q+j;
            unsigned id=i<stop?r[i]:384u;
            values[j]=id<384u?p.coeff[id*128+u]:0u;
        }
        #pragma unroll
        for(int j=0;j<12;j++){
            unsigned v=values[j];
            a+=v&1023u;
            c+=(v>>10)&1023u;
            d+=v>>20;
        }
    }
    if constexpr(SPLIT==2){
        __shared__ int tmp[3][128];
        if(t>=128){tmp[0][u]=a;tmp[1][u]=c;tmp[2][u]=d;}
        __syncthreads();
        if(t>=128)return;
        a+=tmp[0][u];c+=tmp[1][u];d+=tmp[2][u];
    }
    int v[3]={a-n*512,c-n*512,d-n*512};
    #pragma unroll
    for(int k=0;k<3;k++)v[k]+=bias[k]*(n/6)+(counts[k]*b.amount+other[k])*8;
    choose24(p.target,v[0],v[1],v[2]);
}

