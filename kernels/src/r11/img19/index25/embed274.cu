// One full text chunk from immutable local-device and host shards.
// Never export device memory or establish global peer access. The host
// pointer is supplied by this process's own pinned PyTorch tensor.
#include <cuda_runtime.h>
#include <cstdint>
#include <climits>
using V=uint4;
constexpr int VOCAB=129280;
constexpr int WIDTH=5120;
constexpr int TILES=WIDTH*2/sizeof(V);
extern "C" int bind_rows274(const void* cpu,void** dev){
    if(!cpu||!dev||uintptr_t(cpu)%16)return -3;
    cudaPointerAttributes ptr={};
    int rc=cudaPointerGetAttributes(&ptr,cpu);
    if(rc!=0)return rc;
    if(ptr.type!=cudaMemoryTypeHost||!ptr.devicePointer)return -4;
    *dev=ptr.devicePointer;return 0;
}
__device__ __forceinline__ unsigned clean_pair(unsigned v){
    // For the full embedding all-reduce the non-owner ranks contribute +0.
    unsigned a=v&65535u,b=v>>16;
    return (a==32768u?0u:a)|((b==32768u?0u:b)<<16);
}
template<typename I,int BLOCK,bool Z>
__global__ void lookup(const I* __restrict__ ids,const V* __restrict__ ram,
     const int* __restrict__ ix,const V* __restrict__ hot,V* __restrict__ out,
     int count,int max_hot){
    int row=blockIdx.y;
    int col=threadIdx.x+blockIdx.x*BLOCK;
    if(col>=TILES||row>=count)return;
    I val=ids[row];
    V y=make_uint4(0,0,0,0);
    if(val>=0 && val<VOCAB){
        int id=int(val);
        int packed=ix?ix[id]:-1;
        if(unsigned(packed)<unsigned(max_hot)){
            y=hot[packed*TILES+col];
        }else{
            y=ram[id*TILES+col];
        }
        if constexpr(Z){
            y.x=clean_pair(y.x);y.y=clean_pair(y.y);
            y.z=clean_pair(y.z);y.w=clean_pair(y.w);
        }
    }
    out[row*TILES+col]=y;
}
extern "C" int load_rows274(const void* ids,const void* base,const int* index,
       const void* working,void*out,int count,int n,int bytes,int block,int clean,cudaStream_t st){
    if(!ids||!base||!out||count<1||count>4096||n<0||n>VOCAB||(bytes!=4&&bytes!=8)||
       (n>0&&(!working||!index))||uintptr_t(ids)%bytes||uintptr_t(out)%16||uintptr_t(base)%16||
       uintptr_t(working)%16||uintptr_t(index)%4||(clean!=0&&clean!=1))return -1;
    #define DO(T,B,Z) lookup<T,B,Z><<<dim3((TILES+B-1)/B,count),B,0,st>>>((const T*)ids,(const V*)base,index,(const V*)working,(V*)out,count,n)
    #define SZ(T,B) if(clean){DO(T,B,true);}else{DO(T,B,false);}
    #define CASE(B) case B: if(bytes==4){SZ(int,B)}else{SZ(int64_t,B)}break
    switch(block){CASE(32);CASE(64);CASE(128);CASE(160);CASE(320);default:return -2;}
    return int(cudaPeekAtLastError());
}

