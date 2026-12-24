// Sort by *logical* token number before translating page addresses.
// Mode 0 is the original order. Modes 1 and 2 preserve every selected ID
// including any duplicates. A -1 slot is always padding.
#include <cuda_runtime.h>
#include <cub/block/block_radix_sort.cuh>
#include <cstdint>
namespace logical231 {
constexpr unsigned MISSING=0x1fffff;
__device__ __forceinline__ int toslot(unsigned key,const int* table,int width,int shift){
    unsigned page=key>>shift;
    if(key==MISSING||page>=unsigned(width))return -1;
    int place=table[page];
    return place<0?-1:(place<<shift)+int(key&((1u<<shift)-1u));
}
__device__ __forceinline__ int cumulative(int q){
    const int lane=threadIdx.x&31;
    #pragma unroll
    for(int offset=1;offset<=16;offset*=2){
        int up=__shfl_up_sync(0xffffffffu,q,offset);
        q=lane>=offset?up+q:q;
    }
    return q;
}

template<int NT,int Sort>
__global__ void logical_slot(const int* __restrict__ src,int* __restrict__ dest,
                 const int* __restrict__ request,const unsigned char* __restrict__ valid,
                 const int* __restrict__ table,const int* __restrict__ mode,
                 int maxreq,int width,int shift,int pitch,int stride){
    constexpr int EACH=512/NT,BITS=Sort==3?8192:16384;
    using Radix=typename cub::BlockRadixSort<unsigned,NT,EACH>;
    __shared__ typename Radix::TempStorage scratch;
    __shared__ unsigned sets[BITS/32],starts[BITS/32];
    __shared__ int scan[NT/32];
    int i=blockIdx.x,t=threadIdx.x,r=request[i];
    const int* row=src+i*stride;
    int* out=dest+i*512;
    bool ok=(r>=0&&r<maxreq&&valid[i]);
    if(!ok){
        #pragma unroll
        for(int j=0;j<EACH;j++)out[t+j*NT]=-1;
        return;
    }
    const int* map=table+size_t(r)*pitch;
    unsigned key[EACH];
    if(!*mode){
        #pragma unroll
        for(int j=0;j<EACH;j++)out[t+j*NT]=toslot(row[t+j*NT],map,width,shift);
        return;
    }
    bool ascending=true;
    #pragma unroll
    for(int j=0;j<EACH;j++){
        int loc=j*NT+t;
        unsigned v=row[loc];
        key[j]=v<1048576u?v:MISSING;
        if constexpr(Sort&1){
            unsigned prior=loc?row[loc-1]:0;
            ascending&=key[j]>=(prior<1048576u?prior:MISSING);
        }
    }
    if constexpr(Sort&1){
        if(__syncthreads_and(ascending)){
            #pragma unroll
            for(int j=0;j<EACH;j++)out[j*NT+t]=toslot(key[j],map,width,shift);
            return;
        }
    }
    if constexpr(Sort<=3){
        constexpr int WORDS=BITS/32/NT;
        static_assert(WORDS>=1&&WORDS*NT==BITS/32);
        #pragma unroll
        for(int j=0;j<WORDS;j++)sets[j*NT+t]=0;
        #pragma unroll
        for(int j=0;j<EACH;j++)out[t+j*NT]=-1;
        __syncthreads();
        int slow=0;
        #pragma unroll
        for(int j=0;j<EACH;j++){
            unsigned v=key[j];
            if(v<BITS){
                unsigned bit=1u<<(v&31),old=atomicOr(sets+(v>>5),bit);
                slow|=(old&bit)!=0;
            }else slow|=v!=MISSING;
        }
        if(!__syncthreads_or(slow)){
            int u=0,local[WORDS];
            #pragma unroll
            for(int j=0;j<WORDS;j++){
                local[j]=u;
                u+=__popc(sets[t*WORDS+j]);
            }
            int w=t>>5,l=t&31;
            int off=cumulative(u);
            if(l==31)scan[w]=off;
            __syncthreads();
            if(!w){
                int group=cumulative(l<NT/32?scan[l]:0);
                if(l<NT/32)scan[l]=group;
            }
            __syncthreads();
            int begin=off-u+(w?scan[w-1]:0);
            #pragma unroll
            for(int j=0;j<WORDS;j++)starts[t*WORDS+j]=begin+local[j];
            __syncthreads();
            #pragma unroll
            for(int j=0;j<EACH;j++){
                unsigned v=key[j];
                if(v<BITS){
                    unsigned word=v>>5;
                    unsigned z=starts[word]+__popc(sets[word]&((1u<<(v&31))-1u));
                    out[z]=toslot(v,map,width,shift);
                }
            }
            return;
        }
    }
    Radix(scratch).SortBlockedToStriped(key,0,21);
    #pragma unroll
    for(int j=0;j<EACH;j++)out[t+j*NT]=toslot(key[j],map,width,shift);
}
}
extern "C" int logical231_run(const int*x,int*out,const int*req,const unsigned char*valid,
       const int*table,const int*mode,int nr,int rows,int width,int page,int pitch,int stride,int nt,int style,cudaStream_t st){
    if(!x||!out||!req||!valid||!table||!mode||nr<1||rows<1||width<1||pitch<width||stride<512||
        width>32768||(page!=64&&page!=128))return -1;
    int shift=page==128?7:6;
    #define DISPATCH(T,S) if(nt==T&&style==S){logical231::logical_slot<T,S><<<rows,T,0,st>>>(x,out,req,valid,table,mode,nr,width,shift,pitch,stride);return int(cudaPeekAtLastError());}
    DISPATCH(64,0)
    DISPATCH(64,1)
    DISPATCH(64,3)
    DISPATCH(64,5)
    DISPATCH(128,0)
    DISPATCH(128,1)
    DISPATCH(128,3)
    DISPATCH(128,5)
    DISPATCH(256,0)
    DISPATCH(256,1)
    DISPATCH(256,3)
    DISPATCH(256,5)
    DISPATCH(512,0)
    DISPATCH(512,1)
    DISPATCH(512,5)
    #undef DISPATCH
    return -2;
}
