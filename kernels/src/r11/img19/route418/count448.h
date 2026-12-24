#pragma once
#if defined(__CUDACC__)
#define INLINE448 __host__ __device__ __forceinline__
#else
#define INLINE448 inline
#endif
namespace row448 {
INLINE448 unsigned set(int m){
    return 0x11111111u>>(32u-4u*unsigned(m));
}
INLINE448 unsigned indicator(int slot,int m){
    unsigned j=unsigned(slot);
    return j<unsigned(m*6)?1u<<((j/6)*4):0u;
}
INLINE448 unsigned finished(unsigned now,unsigned changed){
    return changed & ~now & (now>>1) & (now>>2);
}
INLINE448 bool invalid(unsigned now,unsigned inc,int m){
    unsigned mask=set(m);
    // One visit per expert and row. A seventh is never legal.
    return !inc || (inc & ~mask) || (now & 0x88888888u) ||
           (now & (now>>1) & (now>>2) & mask);
}
}
#undef INLINE448
