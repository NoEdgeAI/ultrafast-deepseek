// First and last transforms in a private copy-only communication test.
#include <cuda_bf16.h>
namespace scale372 {
template<int Block>
__global__ void encode(const unsigned* src, unsigned char* dest, int words) {
    int pair=blockDim.x*blockIdx.x+threadIdx.x;
    int cohort=pair/(Block/2);
    if(cohort>=words/Block)return;
    unsigned v=src[pair];
    unsigned mx=max(v&0x7fff,(v>>16)&0x7fff);
    const unsigned group=__activemask();
    #pragma unroll
    for(int s=Block/4;s;s>>=1)mx=max(mx,__shfl_xor_sync(group,mx,s,Block/2));
    float limit=__uint_as_float(mx<<16);
    float multiplier=limit>0?__fdiv_rn(127.f,limit):0.f;
    float a=__uint_as_float(v<<16);
    float b=__uint_as_float(v&0xffff0000u);
    int first=__float2int_rn(__fmul_rn(a,multiplier));
    int last=__float2int_rn(__fmul_rn(b,multiplier));
    reinterpret_cast<unsigned short*>(dest)[pair]=(first&255)|((last&255)<<8);
    if(pair%(Block/2)==0)
        reinterpret_cast<float*>(dest+words)[cohort]=__fdiv_rn(limit,127.f);
}
template<int Block>
__global__ void restore(const unsigned char* src, __nv_bfloat162* dest, int words) {
    int pair=blockDim.x*blockIdx.x+threadIdx.x;
    if(pair>=words/2)return;
    int cohort=pair/(Block/2);
    char2 value=reinterpret_cast<const char2*>(src)[pair];
    float scale=reinterpret_cast<const float*>(src+words)[cohort];
    dest[pair]=__floats2bfloat162_rn(__fmul_rn(float(value.x),scale),__fmul_rn(float(value.y),scale));
}
}
