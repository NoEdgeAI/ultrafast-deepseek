#pragma once
#include <cuda/atomic>
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
namespace fold158 {
using BF=__nv_bfloat16;
__device__ __forceinline__ float triton_div(float a,float b){
    float c;
    asm("div.full.f32 %0,%1,%2;":"=f"(c):"f"(a),"f"(b));
    return c;
}
__device__ __forceinline__ BF activation(BF a,BF b,float p){
    float gate=fminf(__bfloat162float(a),10.f);
    float x=fmaxf(-10.f,fminf(10.f,__bfloat162float(b)));
    float expo=__fmul_rn(__fsub_rn(0.f,gate),__uint_as_float(0x3fb8aa3bu)),e;
    asm("ex2.approx.f32 %0,%1;":"=f"(e):"f"(expo));
    float sigmoid=triton_div(1.f,__fadd_rn(e,1.f));
    return __float2bfloat16_rn(__fmul_rn(__fmul_rn(__fmul_rn(gate,sigmoid),x),p));
}
__device__ __forceinline__ BF restore(BF x){
    // The boundary for ceil(log2(amax / 448)) in BF16 is a mantissa
    // of 96. 1e-4 maps to exponent -22 (105 biased). The comparison
    // uses all input bits and the same 32-channel group as the reference.
    unsigned bits=__bfloat16_as_ushort(x)&32767u;
    unsigned highest=__reduce_max_sync(0xffffffffu,bits);
    unsigned exponent=max(113u,(highest+31u)>>7)-8u;
    float scale=__uint_as_float(exponent<<23);
    float z=triton_div(__bfloat162float(x),scale);
    unsigned char f=__nv_cvt_float_to_fp8(z,__NV_SATFINITE,__NV_E4M3);
    __half_raw half=__nv_cvt_fp8_to_halfraw(f,__NV_E4M3);
    float rounded=__half2float(half);
    return __float2bfloat16_rn(__fmul_rn(rounded,scale));
}
template<int U>__device__ __forceinline__ void fold(const float*partial,const float*prob,BF*up,BF*out,int row,int group){
    int t=threadIdx.x&31;
    int g=row*5+(group>>2),u=row*5+((group+10)>>2);
    int lo=(group&3)*32+t,hi=((group+10)&3)*32+t;
    int n0=int(partial[400000+g]),n1=int(partial[400000+u]);
    const float*a=partial+g*13*128+lo;
    const float*b=partial+u*13*128+hi;
    float val=a[0],nxt=b[0];
    #pragma unroll U
    for(int i=1;i<13;i++){
        if(i<n0)val=__fadd_rn(a[128*i],val);
        if(i<n1)nxt=__fadd_rn(b[128*i],nxt);
    }
    BF ga=__float2bfloat16_rn(val),gb=__float2bfloat16_rn(nxt);
    int col=group*32+t;
    if(up){
       up[row*640+col]=ga;up[row*640+320+col]=gb;
    }
    out[row*320+col]=restore(activation(ga,gb,prob[row]));
}
template<int U>__global__ void finish(const float*parts,const float*prob,BF*up,BF*y,int n){
    int task=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(task<n*10)fold<U>(parts,prob,up,y,task/10,task%10);
}

}

