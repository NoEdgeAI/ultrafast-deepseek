namespace compact383 {
inline V convert395(V x,V* expansion) {
    V sign=_mm256_set1_epi16(short(0x8000u));
    V mag=_mm256_andnot_si256(sign,x);
    V d=_mm256_sub_epi16(mag,_mm256_set1_epi16(112<<7));
    V regular=_mm256_cmpeq_epi16(_mm256_max_epu16(_mm256_sub_epi16(d,_mm256_set1_epi16(1)),
                                    _mm256_set1_epi16(2045)),_mm256_set1_epi16(2045));
    V zero=_mm256_cmpeq_epi16(mag,_mm256_setzero_si256());
    V norm=_mm256_or_si256(regular,zero);
    if(__builtin_expect(_mm256_movemask_epi8(norm)!=-1,0)) _mm256_store_si256(expansion,x);
    V result=_mm256_blendv_epi8(_mm256_set1_epi16(2047),d,regular);
    return _mm256_or_si256(_mm256_and_si256(x,sign),_mm256_andnot_si256(zero,result));
}

inline void write395(V* dest,V* spill,V v0,V v1,V v2,V v3) {
    V p=convert395(v0,spill);
    V q=convert395(v1,spill+1);
    V r=convert395(v2,spill+2);
    V s=convert395(v3,spill+3);
    s=_mm256_or_si256(_mm256_and_si256(s,_mm256_set1_epi16(2047)),
                       _mm256_and_si256(_mm256_srli_epi16(s,4),_mm256_set1_epi16(2048)));
    V high=_mm256_set1_epi16(0x7800);
    _mm256_stream_si256(dest,_mm256_or_si256(p,_mm256_and_si256(_mm256_slli_epi16(s,11),high)));
    _mm256_stream_si256(dest+1,_mm256_or_si256(q,_mm256_and_si256(_mm256_slli_epi16(s,7),high)));
    _mm256_stream_si256(dest+2,_mm256_or_si256(r,_mm256_and_si256(_mm256_slli_epi16(s,3),high)));
}
}
