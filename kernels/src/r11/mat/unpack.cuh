#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
// e4m3 -> fp16 is exact for all finite codes. A nonzero code is normal
// even for the smallest e4m3 subnormal. Shift the ten-bit half significand
// to seven bits (the bottom seven were zero). A BF16 with the same exponent
// field has value *2^-112. Multiply by 2^(112+scale-127) in BF16, including
// signed zero. Restrict the scale to keep both factors normal and finite.
__device__ __forceinline__ unsigned restored(unsigned short code,unsigned factor){
    unsigned half2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;":"=r"(half2):"h"(code));
    unsigned tmp=(half2&0x80008000u)|((half2>>3)&0x0fff0fffu);
    unsigned out;
    // SM89 implements BF16x2 multiplication as FMA with negative zero.
    asm("fma.rn.bf16x2 %0, %1, %2, %3;":"=r"(out):"r"(tmp),"r"(factor),"r"(0x80008000u));
    return out;
}
__device__ __forceinline__ uint4 restore4(uint2 v,unsigned factor){
    return make_uint4(restored(v.x,factor),restored(v.x>>16,factor),restored(v.y,factor),restored(v.y>>16,factor));
}
