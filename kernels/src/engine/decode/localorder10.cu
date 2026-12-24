// Sort by *logical* token number before translating page addresses.
// Mode 0 is the original order. Modes 1 and 2 preserve every selected ID
// including any duplicates. A -1 slot is always padding.
#include <cuda_runtime.h>
#include <cub/block/block_radix_sort.cuh>
#include <cstdint>
namespace logical {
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
template<int NT>
__global__ void slots(const int* __restrict__ src,int* __restrict__ dest,
                 const int* __restrict__ request,const unsigned char* __restrict__ valid,
                 const int* __restrict__ table,const int* __restrict__ mode,
                 int maxreq,int width,int shift,int pitch,int stride){
    constexpr int EACH=512/NT;
    static_assert(NT%32==0&&EACH>=1&&EACH*NT==512);
    using Sort=typename cub::BlockRadixSort<unsigned,NT,EACH>;
    __shared__ typename Sort::TempStorage scratch;
    __shared__ unsigned bitmap[512];
    __shared__ int scan[NT/32];
    int i=blockIdx.x,t=threadIdx.x,r=request[i];
    const int* row=src+i*stride;
    int* out=dest+i*512;
    if(r<0||r>=maxreq||!valid[i]){
        #pragma unroll
        for(int j=0;j<EACH;j++)out[j*NT+t]=-1;
        return;
    }
    const int* map=table+size_t(r)*pitch;
    int order=*mode;
    unsigned key[EACH];
    if(order==0){
        #pragma unroll
        for(int k=0;k<EACH;k++){
            int j=k*NT+t;
            unsigned v=row[j];
            out[j]=toslot(v,map,width,shift);
        }
        return;
    }
    #pragma unroll
    for(int k=0;k<EACH;k++){
        unsigned v=row[k*NT+t];
        key[k]=v<1048576u?v:MISSING;
    }
    if(order==2){
        #pragma unroll
        for(int k=0;k<EACH;k++){
            bitmap[k*NT+t]=0;
            out[k*NT+t]=-1;
        }
        __syncthreads();
        int large=0;
        #pragma unroll
        for(int k=0;k<EACH;k++){
            unsigned id=key[k];
            if(id<16384){
                unsigned mask=1u<<(id&31);
                auto previous=atomicOr(bitmap+(id>>5),mask);
                large|=(previous&mask)!=0;
            }else large|=id!=MISSING;
        }
        if(!__syncthreads_or(large)){
            int w=t>>5,l=t&31;
            int n=0;unsigned a[EACH];
            #pragma unroll
            for(int k=0;k<EACH;k++){
                a[k]=bitmap[t*EACH+k];n+=__popc(a[k]);
            }
            int s=cumulative(n);
            if(l==31)scan[w]=s;
            __syncthreads();
            if(!w){
                int total=cumulative(l<NT/32?scan[l]:0);
                if(l<NT/32)scan[l]=total;
            }
            __syncthreads();
            int pos=s-n+(w?scan[w-1]:0);
            #pragma unroll
            for(int k=0;k<EACH;k++){
                unsigned bits=a[k];
                while(bits){
                    unsigned id=(t*EACH+k)*32+(__ffs(bits)-1);
                    out[pos++]=toslot(id,map,width,shift);
                    bits&=bits-1;
                }
            }
            return;
        }
    }
    Sort(scratch).SortBlockedToStriped(key,0,21);
    #pragma unroll
    for(int k=0;k<EACH;k++){
        out[t+k*NT]=toslot(key[k],map,width,shift);
    }
}
}
extern "C" int local_order(const int*x,int*out,const int*req,const unsigned char*valid,
         const int*table,const int*mode,int nr,int rows,int width,int page,int pitch,int stride,int nt,cudaStream_t st){
    if(!x||!out||!req||!valid||!table||!mode||nr<1||rows<1||width<1||pitch<width||stride<512||
        width>32768||(page!=64&&page!=128))return -1;
    int shift=page==128?7:6;
    #define DISPATCH(T) case T: logical::slots<T><<<rows,T,0,st>>>(x,out,req,valid,table,mode,nr,width,shift,pitch,stride);break
    switch(nt){DISPATCH(64);DISPATCH(128);DISPATCH(256);DISPATCH(512);default:return -2;}
    return int(cudaPeekAtLastError());
}

