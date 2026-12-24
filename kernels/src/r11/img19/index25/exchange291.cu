#include "link291.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdio.h>
__device__ __forceinline__ void put(Cell* p,unsigned long long value){
    asm volatile("st.release.sys.global.u64 [%0], %1;"::"l"(p),"l"(value):"memory");
}
__device__ __forceinline__ unsigned long long get(const Cell* p){
    unsigned long long v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];":"=l"(v):"l"(p):"memory");
    return v;
}
__device__ __forceinline__ void await_flag(Flags* f, Cell* p, unsigned long long goal){
    auto start=clock64();
    while(get(p)!=goal){
        if(clock64()-start>15000000000ULL || get(&f->error)!=0) asm volatile("trap;");
        __nanosleep(128);
    }
}
__global__ void barrier291(Flags *f,unsigned* seq,int rank,int phase){
    int t=threadIdx.x;
    unsigned gen=(*seq)+1;
    if(!t)put(f->fence[phase]+rank,gen);
    if(t<8&&t!=rank)await_flag(f,f->fence[phase]+t,gen);
    __syncthreads();
    if(!t&&phase)*seq=gen;
}

#define TRY_LNK(expr) do { auto err=(expr); if (err!=cudaSuccess) return (int)err; }while(0)
extern "C" int take_heads291(void* src,void* dst,void* dev,void* host,void* seq,int rank,int rows,int pitch,int stride,cudaStream_t stream) {
    if(rank<0||rank>=8||pitch!=1536||rows<1280||rows>4096||rows*pitch>stride)return -1;
    auto *h=(uint8_t*)host+HDR;
    int span=(rows+7)/8, first=rank*span, valid=min(span,rows-first);
    if(valid<1)return -1;
    TRY_LNK(cudaMemcpyAsync(h+rank*stride,src,rows*pitch,cudaMemcpyDeviceToHost,stream));
    barrier291<<<1,32,0,stream>>>((Flags*)dev,(unsigned*)seq,rank,0);
    TRY_LNK(cudaPeekAtLastError());
    for(int peer=0;peer<8;++peer) {
        TRY_LNK(cudaMemcpyAsync((char*)dst+peer*valid*pitch,
            h+peer*stride+first*pitch,valid*pitch,cudaMemcpyHostToDevice,stream));
    }
    barrier291<<<1,32,0,stream>>>((Flags*)dev,(unsigned*)seq,rank,1);
    return cudaPeekAtLastError();
}

// Only rank 0 sends the post-Engram state on an interior TP2 chunk.
// All ranks still join both fences before anyone reuses the region.
extern "C" int collect_root291(void* src,void* dst,void* dev,void* host,void* seq,int rank,int rows,int pitch,int stride,cudaStream_t stream) {
    if(rank<0||rank>=8||pitch!=10256||rows<1280||rows>4096||!src||!dev||!host||!seq||(!rank&&!dst))return -1;
    int span=(rows+7)/8, bytes=span*pitch;
    if(bytes>stride)return -2;
    auto *h=(uint8_t*)host+HDR;
    TRY_LNK(cudaMemcpyAsync(h+rank*bytes,src,bytes,cudaMemcpyDeviceToHost,stream));
    barrier291<<<1,32,0,stream>>>((Flags*)dev,(unsigned*)seq,rank,0);
    TRY_LNK(cudaPeekAtLastError());
    if(rank==0)TRY_LNK(cudaMemcpyAsync(dst,h,bytes*8,cudaMemcpyHostToDevice,stream));
    barrier291<<<1,32,0,stream>>>((Flags*)dev,(unsigned*)seq,rank,1);
    return cudaPeekAtLastError();
}
