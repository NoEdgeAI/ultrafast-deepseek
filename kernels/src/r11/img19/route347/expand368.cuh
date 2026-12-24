__device__ __forceinline__ unsigned decode368(unsigned code) {
    return (code & 0x07ff07ffu) | 0x38003800u | ((code & 0x08000800u)<<4);
}

__global__ void expand368(unsigned* dst, const unsigned* overflow, int pairs) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=pairs) return;
    unsigned a=dst[i],b=dst[i+pairs],c=dst[i+2*pairs];
    unsigned d=((a>>12)&0x000f000fu)|((b>>8)&0x00f000f0u)|((c>>4)&0x0f000f00u);
    auto escaped=[]__device__(unsigned x) {
        return ((x&0x7ff)==0x780)||((x&0x07ff0000u)==0x07800000u);
    };
    if(escaped(a)||escaped(b)||escaped(c)||escaped(d)) {
        // The CPU stores 16 aligned words per plane for any exceptional
        // lane. Each thread reads a pair wholly within that vector.
        a=overflow[i];
        b=overflow[i+pairs];
        c=overflow[i+2*pairs];
        d=overflow[i+3*pairs];
    } else {
        a=decode368(a);
        b=decode368(b);
        c=decode368(c);
        d=decode368(d);
    }
    dst[i]=a;
    dst[i+pairs]=b;
    dst[i+2*pairs]=c;
    dst[i+3*pairs]=d;
}
