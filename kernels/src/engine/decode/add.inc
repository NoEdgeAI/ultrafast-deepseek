static inline __m256i bf16(__m256 v){
    auto a=_mm256_castps_si256(v);
    auto lsb=_mm256_and_si256(_mm256_srli_epi32(a,16),_mm256_set1_epi32(1));
    auto rounded=_mm256_add_epi32(a,_mm256_add_epi32(lsb,_mm256_set1_epi32(0x7fff)));
    auto result=_mm256_srli_epi32(rounded,16);
    auto nan=_mm256_castps_si256(_mm256_cmp_ps(v,v,_CMP_UNORD_Q));
    return _mm256_blendv_epi8(result,_mm256_set1_epi32(0x7fff),nan);
}
static inline __m256i accum(const __m256i *src,size_t stride){
    const auto zero=_mm256_setzero_si256();
    auto a=_mm256_load_si256(src);
    __m256 lo=_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero,a));
    __m256 hi=_mm256_castsi256_ps(_mm256_unpackhi_epi16(zero,a));
    #pragma GCC unroll 7
    for(int r=1;r<NRANK;r++){
        a=_mm256_load_si256(src+stride*r);
        lo=_mm256_add_ps(lo,_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero,a)));
        hi=_mm256_add_ps(hi,_mm256_castsi256_ps(_mm256_unpackhi_epi16(zero,a)));
    }
    return _mm256_packus_epi32(bf16(lo),bf16(hi));
}
