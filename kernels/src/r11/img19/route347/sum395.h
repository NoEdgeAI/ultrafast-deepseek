namespace compact383 {
using V=__m256i;
struct FloatAcc {
    __m256 a,b;
    template<bool Init> inline void add(V words) {
        V zero=_mm256_setzero_si256();
        __m256 x=_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero,words));
        __m256 y=_mm256_castsi256_ps(_mm256_unpackhi_epi16(zero,words));
        if constexpr(Init) {a=x;b=y;}
        else {a=_mm256_add_ps(a,x);b=_mm256_add_ps(b,y);}
    }
    V result() const {
        return _mm256_packus_epi32(bf16(a),bf16(b));
    }
};
inline V restore(V v, V mask,const V* ptr) {
    V zero=_mm256_cmpeq_epi16(_mm256_and_si256(v,_mm256_set1_epi16(2047)),_mm256_setzero_si256());
    V result=_mm256_add_epi16(v,_mm256_andnot_si256(zero,_mm256_set1_epi16(Low383<<7)));
    if(__builtin_expect(_mm256_movemask_epi8(mask)!=0,0))
        return _mm256_blendv_epi8(result,_mm256_load_si256(ptr),mask);
    return result;
}

template<bool First>
inline void combine(const V* data,const V* side, FloatAcc& a,FloatAcc& b,FloatAcc& c,FloatAcc& d) {
    V mask=_mm256_set1_epi16(short(0x87ffu));
    V low=_mm256_set1_epi16(2047);
    V p=data[0], q=data[1], r=data[2];
    V x=_mm256_and_si256(p,mask), y=_mm256_and_si256(q,mask), z=_mm256_and_si256(r,mask);
    V lo=_mm256_and_si256(_mm256_srli_epi16(p,11),_mm256_set1_epi16(15));
    V mid=_mm256_and_si256(_mm256_srli_epi16(q,7),_mm256_set1_epi16(0xf0));
    V hi=_mm256_and_si256(_mm256_srli_epi16(r,3),_mm256_set1_epi16(0x700));
    V sign=_mm256_and_si256(_mm256_slli_epi16(r,1),_mm256_set1_epi16(short(0x8000u)));
    V t=_mm256_or_si256(_mm256_or_si256(lo,mid),_mm256_or_si256(hi,sign));
    a.add<First>(restore(x,_mm256_cmpeq_epi16(_mm256_and_si256(x,low),low),side));
    b.add<First>(restore(y,_mm256_cmpeq_epi16(_mm256_and_si256(y,low),low),side+1));
    c.add<First>(restore(z,_mm256_cmpeq_epi16(_mm256_and_si256(z,low),low),side+2));
    d.add<First>(restore(t,_mm256_cmpeq_epi16(_mm256_and_si256(t,low),low),side+3));
}
}
#include "return395.h"
namespace compact383 {
inline void reduce(unsigned char* mem, int stride,int bytes,int id,int count,int policy) {
    const int vectors=bytes/128;
    const int first=vectors*id/count, stop=vectors*(id+1)/count;
    const int pitch=stride/32;
    V* src=reinterpret_cast<V*>(mem);
    V* out=src+8*pitch;
    for(int j=first;j<stop;j++) {
        FloatAcc a,b,c,d;
        combine<true>(src+3*j,src+9*pitch+4*j,a,b,c,d);
        #pragma GCC unroll 1
        for(int rank=1;rank<8;rank++) {
            if((policy&2) && j+6<stop)
                _mm_prefetch(reinterpret_cast<char*>(src+rank*pitch+3*(j+6)),_MM_HINT_T0);
            combine<false>(src+rank*pitch+3*j,src+(9+rank)*pitch+4*j,a,b,c,d);
        }
        if(policy&16) {
            write395(out+3*j,src+17*pitch+4*j,a.result(),b.result(),c.result(),d.result());
        } else {
        _mm256_stream_si256(out+j*4,a.result());
        _mm256_stream_si256(out+j*4+1,b.result());
        _mm256_stream_si256(out+j*4+2,c.result());
        _mm256_stream_si256(out+j*4+3,d.result());
        }
    }
    _mm_sfence();
}
}
