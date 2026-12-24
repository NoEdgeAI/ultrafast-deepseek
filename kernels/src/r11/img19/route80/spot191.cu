// Per-row condition traces for one approved synthetic request. Four
// non-cryptographic integer checksums for change localization, never used
// to infer physical equality, accept tokens, or render model output.
#include <cuda_runtime.h>
#include <stdint.h>
namespace spot191{
__device__ __forceinline__ uint32_t scramble(uint32_t z){
    z^=z>>16;z*=0x21f0aaadu;z^=z>>15;z*=0x735a2d97u;return z^(z>>15);
}
__global__ void rows(const uint32_t*__restrict__ x,uint4*__restrict__ out,int n,int pitch){
    x+=blockIdx.x*pitch;
    const int t=threadIdx.x,l=t&31,k=t>>5;
    uint32_t a=0,b=0,c=0,d=0;
    for(unsigned i=t;i<unsigned(n);i+=128){
        uint32_t datum=x[i];
        uint32_t v=scramble(datum+i*0x94d049bbu);
        a+=v;b^=v;c+=datum*(1u+2u*i);d+=scramble(datum^scramble(i+0x248507u));
    }
    __shared__ uint4 sums[4];
    a=__reduce_add_sync(~0u,a);b=__reduce_xor_sync(~0u,b);
    c=__reduce_add_sync(~0u,c);d=__reduce_add_sync(~0u,d);
    if(!l)sums[k]=make_uint4(a,b,c,d);
    __syncthreads();
    if(!t){
        uint4 result=sums[0];
        #pragma unroll
        for(int i=1;i<4;i++){
           uint4 v=sums[i];
           result.x+=v.x;result.y^=v.y;result.z+=v.z;result.w+=v.w;
        }
        out[blockIdx.x]=result;
    }
}
}
extern "C" int stage191(const unsigned*x,unsigned*out,int n,int bytes,int pitch,cudaStream_t stream){
    if(!x||!out||n<1||n>1024||bytes<4||bytes>262144||pitch<bytes||pitch>524288||
       (unsigned(bytes|pitch)&3u)||(uintptr_t(x)&3u)||(uintptr_t(out)&15u))return -17;
    spot191::rows<<<n,128,0,stream>>>(x,(uint4*)out,bytes/4,pitch/4);
    return int(cudaPeekAtLastError());
}
