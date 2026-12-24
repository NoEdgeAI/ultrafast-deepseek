// Exact FP32 transition dots for common predecessor tokens, all output
// words retained. Cache construction and misses use the same lane order as
// score_dense and score_limit. No state or update across requests.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace transition175 {
using bf=__nv_bfloat16;
__device__ __forceinline__ float dot(const bf*w,const bf*emb,int lane){
    uint4 a[4],b[4];
    #pragma unroll
    for(int j=0;j<4;j++){
        a[j]=reinterpret_cast<const uint4*>(w)[lane*4+j];
        b[j]=reinterpret_cast<const uint4*>(emb)[lane*4+j];
    }
    float acc=0.f;
    #pragma unroll
    for(int j=0;j<32;j++){
        acc=__fmaf_rn(__bfloat162float(reinterpret_cast<bf*>(a)[j]),
                      __bfloat162float(reinterpret_cast<bf*>(b)[j]),acc);
    }
    #pragma unroll
    for(int j=4;j;j/=2)acc=__fadd_rn(acc,__shfl_xor_sync(~0u,acc,j,8));
    return acc;
}
__global__ void prime(const bf*__restrict__ w,const bf*__restrict__ embeds,
        const int*__restrict__ idx,float*__restrict__ cache,int n){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    int id=idx[blockIdx.y],row=t/8;
    if(row>=n||unsigned(id)>=129280u)return;
    float p=dot(w+row*256,embeds+id*256,t%8);
    if(!(t&7))cache[blockIdx.y*n+row]=p;
}
template<int CTA>
__global__ void draw(const bf*__restrict__ w,const bf*__restrict__ embed,
     const bf*__restrict__ src,bf*__restrict__ out,const int*__restrict__ limit,
     const void*__restrict__ prev,const int*__restrict__ lookup,
     const float*__restrict__ cache,int bits,int n,int i,int size){
    int t=blockIdx.x*CTA+threadIdx.x;
    if(limit&&i>=*limit){
        if(t<n/8)reinterpret_cast<uint4*>(out)[t]=make_uint4(0xff80ff80u,0xff80ff80u,0xff80ff80u,0xff80ff80u);
        return;
    }
    int64_t id=bits==32?int64_t(*static_cast<const int*>(prev)):*static_cast<const int64_t*>(prev);
    int local=(id>=0&&id<129280)?lookup[id]:-1;
    if(unsigned(local)<unsigned(size)){
        if(t<n)out[t]=__float2bfloat16_rn(__fadd_rn(cache[local*n+t],__bfloat162float(src[t])));
        return;
    }
    for(int row=t/8;row<n;row+=gridDim.x*(CTA/8)){
        float p=dot(w+row*256,embed,t%8);
        if(!(t&7))out[row]=__float2bfloat16_rn(__fadd_rn(p,__bfloat162float(src[row])));
    }
}
}
using namespace transition175;
extern "C" int cache175(const bf* w,const bf* embeds,const int* idx,float* cache,
         int size,int n,cudaStream_t st){
    if(!w||!embeds||!idx||!cache||size<1||size>4096||(n!=16384&&n!=14592)||
       ((uintptr_t(w)|uintptr_t(embeds)|uintptr_t(cache))&15))return -17;
    prime<<<dim3((n+15)/16,size),128,0,st>>>(w,embeds,idx,cache,n);
    return cudaPeekAtLastError();
}
extern "C" int score175(const bf* w,const bf* embed,const bf* src,
     bf* out,const int* limit,const void* prev,const int* lookup,const float* cache,
     int bits,int n,int i,int size,int ct,int tasks,cudaStream_t st){
    if(!w||!embed||!src||!out||!prev||!lookup||!cache||(n!=16384&&n!=14592)||
       (bits!=32&&bits!=64)||i<0||i>6||size<1||size>4096||tasks*ct<16384||tasks>2048||
       ((uintptr_t(w)|uintptr_t(embed)|uintptr_t(out)|uintptr_t(cache))&15))return -19;
    #define CALL(C) if(ct==C){draw<C><<<tasks,C,0,st>>>(w,embed,src,out,limit,prev,lookup,cache,bits,n,i,size);return int(cudaPeekAtLastError());}
    CALL(64) CALL(128) CALL(256)
    #undef CALL
    return -20;
}
