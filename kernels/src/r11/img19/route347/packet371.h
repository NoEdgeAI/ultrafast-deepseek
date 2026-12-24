#pragma once
#include "wave.h"

// In the ordinary exponent range [64,191], exponent bits 7 and 6 differ.
// Their complement relationship leaves one self-identifying bit per BF16.
// All other encodings, including signed zeros, have a full-epoch extension.
namespace packet371 {
using Bits = unsigned long long;
constexpr Bits field=0x4000400040004000ull;
constexpr Bits extra=0x4000000000000000ull;
constexpr Bits identity=field^extra;
#ifdef __CUDACC__
#define INLINE371 __host__ __device__ __forceinline__
#else
#define INLINE371 inline __attribute__((always_inline))
#endif
INLINE371 Bits stamp(Bits step) {
    unsigned id=(step-1ull)%7+1;
    return (Bits(id&1)<<14)|(Bits(id&2)<<29)|(Bits(id&4)<<44);
}
INLINE371 Bits bits(Bits raw,Bits tag) {
    bool skip=((raw^(raw<<1))&field)==field;
    return (raw&~field) | tag | (skip?0:extra);
}
INLINE371 Bits extension(Bits raw,Bits step) {
    return (step<<4)|((raw>>14)&1)|((raw>>29)&2)|((raw>>44)&4)|((raw>>59)&8);
}
INLINE371 Bits plain(Bits x) {
    return (x&~field)|((~x<<1)&field);
}
INLINE371 Bits wide(Bits x,Bits side) {
    return (x&~field)|((side&1)<<14)|((side&2)<<29)|((side&4)<<44)|((side&8)<<59);
}
INLINE371 bool fresh(Bits x,Bits tag) {
    return ((x^tag)&identity)==0;
}
#undef INLINE371
}

extern "C" void* crew371(Region* area,int m,int count,int interleave,int rounds,int hint,
                          int affinity,int store,int enable,unsigned long long base);
extern "C" int stop371(void* ptr);
