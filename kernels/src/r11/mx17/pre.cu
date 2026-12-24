#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
__global__ void encode(const uint4* __restrict__ rows,uint2* __restrict__ encoded,uint8_t* __restrict__ table,int n){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    uint4 a={};
    if(t<n)a=rows[t];
    unsigned p=__vmaxu2(a.x&0x7fff7fff,a.y&0x7fff7fff);
    unsigned q=__vmaxu2(a.z&0x7fff7fff,a.w&0x7fff7fff);
    unsigned hi=__vmaxu2(p,q);
    int mag=max(hi>>16,hi&65535u);
    mag=max(mag,__shfl_xor_sync(0xffffffffu,mag,1));
    mag=max(mag,__shfl_xor_sync(0xffffffffu,mag,2));
    if(t>=n)return;
    int power=max(105,(mag>>7)-8+int((mag&127)>96));
    if((t&3)==0)table[t/4]=power;
    float inv=__int_as_float((254-power)<<23);
    unsigned short v[4];
    #pragma unroll
    for(int j=0;j<4;j++){
        float2 pair=__bfloat1622float2(reinterpret_cast<__nv_bfloat162*>(&a)[j]);
        pair.x*=inv;pair.y*=inv;
        v[j]=__nv_cvt_float2_to_fp8x2(pair,__NV_SATFINITE,__NV_E4M3);
    }
    encoded[t]=make_uint2(unsigned(v[0])|(unsigned(v[1])<<16),unsigned(v[2])|(unsigned(v[3])<<16));
}
extern "C" int pre17(const uint4*x,uint2*t,uint8_t*scale,int m,int k,int threads,cudaStream_t st){
    if(m<=0||m>8||k<=0||k>5120||k%32||!x||!t||!scale||threads%32||threads<32||threads>512)return -90;
    int n=m*k/8;
    encode<<<(n+threads-1)/threads,threads,0,st>>>(x,t,scale,n);
    return int(cudaPeekAtLastError());
}
