// Three 16-bit planes hold four 12-bit codes. The original sign remains in
// bit 15. A reserved magnitude redirects the affected pair to a side slot.
namespace compact383 {
__device__ __forceinline__ unsigned pack(unsigned v, unsigned* escape) {
    unsigned a=(v&0x7fffu)-(Low383<<7);
    unsigned b=((v>>16)&0x7fffu)-(Low383<<7);
    if (a>=2047u || b>=2047u) {
        *escape=v;
        __threadfence_system();
        a=min(a,2047u);
        b=min(b,2047u);
    }
    return (v&0x80008000u)|a|(b<<16);
}

__global__ void encode(const unsigned* input,unsigned* tx,unsigned* escape,int n) {
    int index=blockDim.x*blockIdx.x+threadIdx.x;
    if(index>=n/4) return;
    // Eight adjacent 32-bit pairs feed one aligned AVX2 vector.
    int first=(index/8)*32+(index%8);
    int out=(index/8)*24+(index%8);
    unsigned p=pack(input[first],escape+first);
    unsigned q=pack(input[first+8],escape+first+8);
    unsigned r=pack(input[first+16],escape+first+16);
    unsigned s=pack(input[first+24],escape+first+24);
    s=(s&0x07ff07ffu)|((s>>4)&0x08000800u);
    tx[out]=p|((s<<11)&0x78007800u);
    tx[out+8]=q|((s<<7)&0x78007800u);
    tx[out+16]=r|((s<<3)&0x78007800u);
}
}
