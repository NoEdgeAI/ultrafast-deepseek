#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "deepseek_v41_mixed_sparse.cuh"
using namespace flashinfer::deepseek_v41;
namespace r13 {
template<int S,int NT,bool PACK>
__global__ void combine(V41MergeParams p){
    int token=blockIdx.x,head=blockIdx.y,t=threadIdx.x;
    int start=(token*S*8+head);
    __shared__ float lse[S];
    __shared__ float weights[S];
    __shared__ float total;
    if(t<S)lse[t]=p.partial_lse[start+8*t];
    __syncthreads();
    // Intra-warp max does not reorder the FP32 sum. The denominator
    // and every numerator have the original left-to-right split order.
    if(t<32){
        float peak=lse[t%S];
        if constexpr(S>32){if(t+32<S)peak=fmaxf(peak,lse[t+32]);}
        #pragma unroll
        for(int q=16;q>0;q>>=1)peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,q));
        float scale=peak>-CUDART_INF_F ? expf(lse[t%S]-peak):0.f;
        if(t<S)weights[t]=scale;
        if constexpr(S>32)if(t+32<S)weights[t+32]=peak>-CUDART_INF_F?expf(lse[t+32]-peak):0.f;
        __syncwarp();
        if(t==0){
            float z=0.f;
            #pragma unroll
            for(int k=0;k<S;k++)z+=weights[k];
            total=z;
        }
    }
    int pos=blockIdx.z*NT+t;
    int base=start*512;
    if constexpr(PACK){
        unsigned word[S];
        #pragma unroll
        for(int k=0;k<S;k++)
            word[k]=reinterpret_cast<const unsigned*>(p.partial_out+base+k*4096)[pos];
        __syncthreads();
        float l=0.f,r=0.f;
        #pragma unroll
        for(int k=0;k<S;k++){
            const float2 pair=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&word[k]));
            l+=pair.x*weights[k]; r+=pair.y*weights[k];
        }
        float denom=total;
        store_v41_inv_rope_pair(p.epilogue,token,head,2*pos,denom>0?l/denom:0.f,denom>0?r/denom:0.f);
    }else{
        bf16 values[S];
        #pragma unroll
        for(int k=0;k<S;k++)values[k]=p.partial_out[base+k*4096+pos];
        __syncthreads();
        float a=0.f;
        #pragma unroll
        for(int k=0;k<S;k++)a+=__bfloat162float(values[k])*weights[k];
        float denom=total,z=denom>0?a/denom:0.f;
        float b=__shfl_xor_sync(0xffffffffu,z,1);
        if(!(pos&1))store_v41_inv_rope_pair(p.epilogue,token,head,pos,z,b);
    }
}
template<int S>
int launch(int type,int m,V41MergeParams p,cudaStream_t st){
    #define CALL(J,T,PACKED) case J: combine<S,T,PACKED><<<dim3(m,8,(PACKED?256:512)/T),T,0,st>>>(p);break;
    switch(type){
      case 0:deepseek_v41_mixed_sparse_merge_kernel<true><<<dim3(m,8),256,0,st>>>(p);break;
      CALL(1,64,true)
      CALL(2,128,true)
      CALL(3,256,true)
      CALL(4,64,false)
      CALL(5,128,false)
      CALL(6,256,false)
      default:return -2;
    }
    return int(cudaPeekAtLastError());
}
}
template<int S,int NT,bool PACK>
__device__ __forceinline__ void combine378(V41MergeParams p,int token,int head,int plane){
    int t=threadIdx.x;
    int start=(token*S*8+head);
    __shared__ float lse[S];
    __shared__ float weights[S];
    __shared__ float total;
    if(t<S)lse[t]=p.partial_lse[start+8*t];
    __syncthreads();
    // Intra-warp max does not reorder the FP32 sum. The denominator
    // and every numerator have the original left-to-right split order.
    if(t<32){
        float peak=lse[t%S];
        if constexpr(S>32){if(t+32<S)peak=fmaxf(peak,lse[t+32]);}
        #pragma unroll
        for(int q=16;q>0;q>>=1)peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,q));
        float scale=peak>-CUDART_INF_F ? expf(lse[t%S]-peak):0.f;
        if(t<S)weights[t]=scale;
        if constexpr(S>32)if(t+32<S)weights[t+32]=peak>-CUDART_INF_F?expf(lse[t+32]-peak):0.f;
        __syncwarp();
        if(t==0){
            float z=0.f;
            #pragma unroll
            for(int k=0;k<S;k++)z+=weights[k];
            total=z;
        }
    }
    int pos=plane*NT+t;
    int base=start*512;
    if constexpr(PACK){
        unsigned word[S];
        #pragma unroll
        for(int k=0;k<S;k++)
            word[k]=reinterpret_cast<const unsigned*>(p.partial_out+base+k*4096)[pos];
        __syncthreads();
        float l=0.f,r=0.f;
        #pragma unroll
        for(int k=0;k<S;k++){
            const float2 pair=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&word[k]));
            l+=pair.x*weights[k]; r+=pair.y*weights[k];
        }
        float denom=total;
        store_v41_inv_rope_pair(p.epilogue,token,head,2*pos,denom>0?l/denom:0.f,denom>0?r/denom:0.f);
    }else{
        bf16 values[S];
        #pragma unroll
        for(int k=0;k<S;k++)values[k]=p.partial_out[base+k*4096+pos];
        __syncthreads();
        float a=0.f;
        #pragma unroll
        for(int k=0;k<S;k++)a+=__bfloat162float(values[k])*weights[k];
        float denom=total,z=denom>0?a/denom:0.f;
        float b=__shfl_xor_sync(0xffffffffu,z,1);
        if(!(pos&1))store_v41_inv_rope_pair(p.epilogue,token,head,pos,z,b);
    }
}

#include "project378.cuh"
