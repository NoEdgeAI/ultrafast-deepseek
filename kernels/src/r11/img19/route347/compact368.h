// Encode the *result* of the original BF16 reduction. Three planes hold a
// lossless common-range representation. A fourth output plane is reconstructed
// in place on each receiving device. Escapes have an uncompressed host copy.
static inline __m256i code368(__m256i v) {
    const auto mag = _mm256_and_si256(v,_mm256_set1_epi16(0x7fff));
    const auto shifted = _mm256_sub_epi16(mag,_mm256_set1_epi16(112*128));
    const auto clipped = _mm256_min_epu16(shifted,_mm256_set1_epi16(15*128));
    const auto sign = _mm256_srli_epi16(_mm256_and_si256(v,_mm256_set1_epi16(-32768)),4);
    return _mm256_or_si256(sign,clipped);
}

static inline void encode368(unsigned char* mem,size_t stride,int bytes,int rank,int workers,int nt) {
    const size_t vectors=bytes/128;
    auto* data=reinterpret_cast<const __m256i*>(mem);
    auto* out=reinterpret_cast<__m256i*>(mem+8*stride);
    auto* overflow=reinterpret_cast<__m256i*>(mem+9*stride);
    const size_t start=vectors*rank/workers;
    const size_t stop=vectors*(rank+1)/workers;
    const auto low=_mm256_set1_epi16(0x7ff);
    const auto limit=_mm256_set1_epi16(15*128-1);
    const auto high=_mm256_set1_epi16(-4096);
    for(size_t j=start;j<stop;++j) {
        auto a=accum(data+j,stride/32);
        auto b=accum(data+j+vectors,stride/32);
        auto c=accum(data+j+vectors*2,stride/32);
        auto d=accum(data+j+vectors*3,stride/32);
        auto p=code368(a);
        auto q=code368(b);
        auto r=code368(c);
        auto s=code368(d);
        auto x=_mm256_max_epu16(_mm256_and_si256(p,low),_mm256_and_si256(q,low));
        auto y=_mm256_max_epu16(_mm256_and_si256(r,low),_mm256_and_si256(s,low));
        auto bad=_mm256_cmpgt_epi16(_mm256_max_epu16(x,y),limit);
        if(_mm256_movemask_epi8(bad)) {
            _mm256_store_si256(overflow+j,a);
            _mm256_store_si256(overflow+j+vectors,b);
            _mm256_store_si256(overflow+j+vectors*2,c);
            _mm256_store_si256(overflow+j+vectors*3,d);
        }
        p=_mm256_or_si256(p,_mm256_slli_epi16(s,12));
        q=_mm256_or_si256(q,_mm256_and_si256(_mm256_slli_epi16(s,8),high));
        r=_mm256_or_si256(r,_mm256_and_si256(_mm256_slli_epi16(s,4),high));
        if(nt&1) {
            _mm256_stream_si256(out+j,p);
            _mm256_stream_si256(out+j+vectors,q);
            _mm256_stream_si256(out+j+vectors*2,r);
        } else {
            _mm256_store_si256(out+j,p);
            _mm256_store_si256(out+j+vectors,q);
            _mm256_store_si256(out+j+vectors*2,r);
        }
    }
    _mm_sfence();
}
