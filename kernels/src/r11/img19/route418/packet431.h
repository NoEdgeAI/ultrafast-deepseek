#pragma once
// Bit-identical pairwise transpose for the existing 4-BF16 / 7-bit generation protocol.
// A slow or exceptional value always uses the original full-epoch escape handler.
#ifdef __CUDACC__
#define F431 __device__ __forceinline__
#else
#define F431 inline
#endif
namespace form431 {
using U=unsigned long long;
F431 unsigned lower(unsigned w,unsigned& invalid) {
    // Biased exponent [96,158] maps into shifted unsigned [0x8000,0x9f7f].
    // Both 16-bit words remain independent: neither addition carries.
    unsigned lane=(w&0x7fff7fffu)+0x50005000u;
    invalid|=(~lane&0x80008000u)|((lane+0x00800080u)&0x60006000u);
    unsigned code=(lane&0x1fff1fffu)|((w>>2)&0x20002000u);
    return (code&0x3fffu)|((code>>2)&0x0fffc000u);
}
F431 U encode(U word,U tag,unsigned& invalid) {
    unsigned a=lower(unsigned(word),invalid);
    unsigned b=lower(unsigned(word>>32),invalid);
    return U(a)|(U(b)<<28)|tag;
}
F431 unsigned expand(unsigned raw) {
    unsigned code=(raw&0x3fff)|((raw<<2)&0x3fff0000u);
    unsigned field=code&0x1fff1fffu;
    // 63 was reserved for zero/subnormal: remove the 159 exponent bias there.
    unsigned zero=(((field&0x1f801f80u)+0x00800080u)&0x20002000u)>>13;
    return ((field+0x30003000u)-zero*0x4f80u)|((code&0x20002000u)<<2);
}
F431 U decode(U data) {
    return U(expand(unsigned(data)))|(U(expand(unsigned(data>>28)))<<32);
}
}
#undef F431
