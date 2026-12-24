// Input magnitudes 1..2046 name the ordinary interval; 0 preserves the
// sign of zero; 2047 points to a side word with the complete source pair.
namespace channel395 {
__device__ __forceinline__ unsigned code(unsigned mag) {
    unsigned d=mag-(110u<<7);
    return !mag ? 0 : d>0 && d<2047u ? d : 2047u;
}
__device__ __forceinline__ unsigned compact(unsigned v,unsigned* extra) {
    unsigned p=code(v&0x7fffu),q=code((v>>16)&0x7fffu);
    if(p==2047u || q==2047u) *extra=v;
    return (v&0x80008000u)|p|(q<<16);
}

__global__ void encode(const unsigned* input,unsigned* tx,unsigned* escape,int n) {
    int ix=blockDim.x*blockIdx.x+threadIdx.x;
    if(ix>=n/4)return;
    int first=(ix/8)*32+(ix&7);
    int out=(ix/8)*24+(ix&7);
    unsigned p=compact(input[first],escape+first);
    unsigned q=compact(input[first+8],escape+first+8);
    unsigned r=compact(input[first+16],escape+first+16);
    unsigned s=compact(input[first+24],escape+first+24);
    s=(s&0x07ff07ffu)|((s>>4)&0x08000800u);
    tx[out]=p|((s<<11)&0x78007800u);
    tx[out+8]=q|((s<<7)&0x78007800u);
    tx[out+16]=r|((s<<3)&0x78007800u);
}

__device__ __forceinline__ unsigned restore(unsigned x,const unsigned* ext) {
    unsigned a=x&2047u,b=(x>>16)&2047u;
    if(a==2047u||b==2047u)return *ext;
    return (x&0x80008000u)|(a?a+(112u<<7):0u)|((b?b+(112u<<7):0u)<<16);
}
__global__ void decode(const unsigned* packet,const unsigned* spill,unsigned* dst,int n) {
    int ix=blockDim.x*blockIdx.x+threadIdx.x;
    if(ix>=n/4)return;
    int start=(ix/8)*24+(ix&7);
    int out=(ix/8)*32+(ix&7);
    unsigned a=packet[start],b=packet[start+8],c=packet[start+16];
    unsigned d=((a>>11)&0x000f000fu)|((b>>7)&0x00f000f0u)|
               ((c>>3)&0x07000700u)|((c<<1)&0x80008000u);
    dst[out]=restore(a,spill+out);
    dst[out+8]=restore(b,spill+out+8);
    dst[out+16]=restore(c,spill+out+16);
    dst[out+24]=restore(d,spill+out+24);
}
}
