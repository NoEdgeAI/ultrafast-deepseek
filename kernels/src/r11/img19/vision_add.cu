// Local emulation of the 102 input[0..7] BF16 -> FP32 add -> BF16 combine.
// No device peer access. Only private tensors in one local GPU context.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
using B=__nv_bfloat16;
using U=uint4;
struct Args { const U* __restrict__ ptr[8]; };
__global__ void sum8(const Args x,U * __restrict__ y,int n){
 int i=int(blockIdx.x)*int(blockDim.x)+int(threadIdx.x);
 if(i>=n)return;
 U v[8],dst;
 #pragma unroll
 for(int r=0;r<8;++r)v[r]=x.ptr[r][i];
 #pragma unroll
 for(int j=0;j<8;++j){
   float val=__bfloat162float(reinterpret_cast<B*>(&v[0])[j]);
   #pragma unroll
   for(int k=1;k<8;++k)val=__fadd_rn(val,__bfloat162float(reinterpret_cast<B*>(&v[k])[j]));
   reinterpret_cast<B*>(&dst)[j]=__float2bfloat16_rn(val);
 }
 y[i]=dst;
}
extern "C" int vsum(const U* a,const U*b,const U*c,const U*d,const U*e,const U*f,const U*g,const U*h,U*out,int count,cudaStream_t s){
 if(!out||count<=0||(count%1024)||count>1024*10000||(uintptr_t(out)&15))return -1;
 Args x{{a,b,c,d,e,f,g,h}};
 for(int j=0;j<8;j++)if(!x.ptr[j]||(uintptr_t(x.ptr[j])&15))return -2;
 int n=count/8;
 sum8<<<(n+255)/256,256,0,s>>>(x,out,n);
 return int(cudaPeekAtLastError());
}

