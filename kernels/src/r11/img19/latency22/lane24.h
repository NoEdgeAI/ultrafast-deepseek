#pragma once
// Four exact BF16 values fit in one 64-bit tagged word in the usual case.
// A scalar stores the sign and mantissa in their original positions. A
// zero exponent remains zero. Exponents 64 to 190 use codes 1 through 127.
// One bit per scalar is then free: three tag bits, one exceptional flag.
// Every bit of other codes uses a second cell with its own full sequence.
#include "wave.h"
namespace service24 {
using Q=unsigned long long;
constexpr Q bits=0x4000400040004000ull,rare=0x4000000000000000ull;
constexpr Q route=bits^rare;
constexpr Q zero=0x3f803f803f803f80ull;
constexpr Q low=0x1f801f801f801f80ull;
#ifdef __CUDACC__
#define ON24 __host__ __device__ __forceinline__
#else
#define ON24 inline __attribute__((always_inline))
#endif
ON24 Q stamp(Q step){
    unsigned z=(step-1)%7+1;
    return (Q(z&1)<<14)|(Q(z&2)<<29)|(Q(z&4)<<44);
}
ON24 Q side(Q raw,Q step){
    return (step<<4)|((raw>>14)&1)|((raw>>29)&2)|((raw>>44)&4)|((raw>>59)&8);
}
ON24 Q merge(Q raw,Q spill){
    return (raw&~bits)|((spill&1)<<14)|((spill&2)<<29)|((spill&4)<<44)|((spill&8)<<59);
}
ON24 Q pack(Q raw,Q tag){
    Q val=tag;bool other=false;
    #ifdef __CUDACC__
    #pragma unroll
    #endif
    for(int i=0;i<4;i++){
        unsigned a=unsigned(raw>>(i*16))&65535;
        unsigned exp=(a>>7)&255u;
        unsigned r=exp?exp-63:0;
        other|=exp==63u||r>127u;
        val|=Q((a&0x807fu)|((r&127u)<<7))<<(16*i);
    }
    return other?((raw&~bits)|rare|tag):val;
}
ON24 Q ordinary(Q msg){
    Q val=0;
    #ifdef __CUDACC__
    #pragma unroll
    #endif
    for(int i=0;i<4;i++){
        unsigned a=unsigned(msg>>(16*i))&0xbfff;
        a+=(a&0x3f80)?0x1f80:0;
        val|=Q(a)<<(16*i);
    }
    return val;
}
#undef ON24
}
extern "C" void* threads24(Region*h,int devices,int workers,int n,int policy,int aff,int rounds,int hint);
extern "C" int finish24(void*p);
