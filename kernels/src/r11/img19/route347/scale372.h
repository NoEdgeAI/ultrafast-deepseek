// Synthetic wire-format benchmark only. Verify each SIMD operation against
// the scalar codec and separately quantify the change from BF16 delivery.
#pragma once
#include <immintrin.h>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstring>

namespace scale372 {
inline float horizontal(__m256 v) {
    __m128 high=_mm256_extractf128_ps(v,1);
    __m128 x=_mm_max_ps(_mm256_castps256_ps128(v),high);
    x=_mm_max_ps(x,_mm_movehl_ps(x,x));
    x=_mm_max_ps(x,_mm_shuffle_ps(x,x,0x55));
    return _mm_cvtss_f32(x);
}
inline __m256i convert(const __m256* x,__m256 inverse) {
    __m256i lanes[4];
    #pragma GCC unroll 4
    for(int i=0;i<4;i++)lanes[i]=_mm256_cvtps_epi32(_mm256_mul_ps(x[i],inverse));
    auto a=_mm256_packs_epi32(lanes[0],lanes[1]);
    auto b=_mm256_packs_epi32(lanes[2],lanes[3]);
    return _mm256_permutevar8x32_epi32(_mm256_packs_epi16(a,b),_mm256_setr_epi32(0,4,1,5,2,6,3,7));
}
template<int Block>
inline void reduce(uint8_t* memory,size_t stride,int bytes,int rank,int workers,int policy) {
    constexpr int streams=8;
    const int words=bytes/2;
    const int groups=words/Block;
    const int first=groups*rank/workers,last=groups*(rank+1)/workers;
    const auto sign=_mm256_set1_ps(-0.0f);
    auto out=memory+streams*stride;
    auto output_scale=reinterpret_cast<float*>(out+words);
    for(int j=first;j<last;j++) {
        __m256 sum[Block/8];
        #pragma GCC unroll 8
        for (int z=0;z<Block/8;z++)sum[z]=_mm256_setzero_ps();
        #pragma GCC unroll 2
        for(int r=0;r<streams;r++) {
            const auto q=memory+r*stride;
            const auto* scale=reinterpret_cast<const float*>(q+words);
            auto expand=_mm256_broadcast_ss(scale+j);
            #pragma GCC unroll 8
            for(int z=0;z<Block/8;z++){
                auto p=reinterpret_cast<const __m128i*>(q+j*Block+8*z);
                auto a=_mm256_cvtepi8_epi32(_mm_loadl_epi64(p));
                auto v=_mm256_cvtepi32_ps(a);
                sum[z]=_mm256_add_ps(sum[z],_mm256_mul_ps(v,expand));
            }
        }
        auto maximum=_mm256_setzero_ps();
        #pragma GCC unroll 8
        for(int z=0;z<Block/8;z++)
            maximum=_mm256_max_ps(maximum,_mm256_andnot_ps(sign,sum[z]));
        float a=horizontal(maximum);
        float inv=a>0 ? 127.f/a : 0.f;
        output_scale[j]=a/127.f;
        #pragma GCC unroll 2
        for(int z=0;z<Block/32;z++) {
            auto v=convert(sum+4*z,_mm256_set1_ps(inv));
            auto dst=reinterpret_cast<__m256i*>(out+j*Block+32*z);
            if(policy & 1) _mm256_stream_si256(dst,v);
            else _mm256_store_si256(dst,v);
        }
    }
    _mm_sfence();
}
}
