// One row per eight lanes. Preserve the FP32 reduction order observed for
// BF16 baddbmm_([1,1024,256],[1,256,1]) on the p102 torch/CUDA build.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
using bf=__nv_bfloat16;
template<int BLOCK>
__global__ __launch_bounds__(BLOCK) void mark(const bf * __restrict__ w,
        const bf * __restrict__ emb,bf * __restrict__ base,
        const int64_t* __restrict__ ids,bf * __restrict__ dense){
    int t=(blockIdx.x*BLOCK+threadIdx.x);
    int lane=t&7, row=t>>3;
    int idx=(int)ids[row];
    uint4 a[4],b[4];
    #pragma unroll
    for(int j=0;j<4;++j){
        a[j]=reinterpret_cast<const uint4*>(w+idx*256)[lane*4+j];
        b[j]=reinterpret_cast<const uint4*>(emb)[lane*4+j];
    }
    float dot=0.f;
    #pragma unroll
    for(int j=0;j<32;++j){
        float v=__bfloat162float(reinterpret_cast<const bf*>(a)[j]);
        float q=__bfloat162float(reinterpret_cast<const bf*>(b)[j]);
        dot=__fmaf_rn(v,q,dot);
    }
    #pragma unroll
    for(int sh=4;sh>0;sh/=2)dot=__fadd_rn(dot,__shfl_xor_sync(0xffffffff,dot,sh,8));
    if(lane==0) {
        bf val=__float2bfloat16_rn(__fadd_rn(dot,__bfloat162float(base[row])));
        base[row]=val;
        dense[idx]=val;
    }
}
extern "C" int score(const bf *w,const bf *emb,bf *v,const int64_t *ids,bf *dense,cudaStream_t stream,int block){
#define LAUNCH(B) case B:mark<B><<<8192/B,B,0,stream>>>(w,emb,v,ids,dense);break
    switch(block){LAUNCH(32);LAUNCH(64);LAUNCH(128);LAUNCH(256);default:return -1;}
    return cudaPeekAtLastError();
}
