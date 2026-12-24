// BF16 partial sum order replay on one GPU. Values are already row-sharded.
// Only invoked on per-shape trees that passed two independent order checks.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
using V=uint4;
using D=unsigned long long;
using P=__nv_bfloat162;
struct Frag { const V* __restrict__ ptr[8]; };
__device__ __forceinline__ V add4(V a,V b){
 V y;
 #pragma unroll
 for(int k=0;k<4;k++)reinterpret_cast<P*>(&y)[k]=__hadd2(reinterpret_cast<P*>(&a)[k],reinterpret_cast<P*>(&b)[k]);
 return y;
}
template<bool LOOP>
__global__ void replay(Frag input,V* __restrict__ result,const D* __restrict__ order,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n)return;
 D code=order[i>>3];
 if constexpr(LOOP){
   V y=input.ptr[code&7][i];
   #pragma unroll
   for(int j=1;j<8;++j)y=add4(y,input.ptr[(code>>(3*j))&7][i]);
   result[i]=y;
 }else{
   V regs[15];
   #pragma unroll
   for(int j=0;j<8;++j)regs[j]=input.ptr[j][i];
   #pragma unroll
   for(int j=0;j<7;++j){
      int k=int(code>>(8*j))&255;
      int x=k&15,y=k>>4;
      if(x>=8+j||y>=8+j)return;
      regs[8+j]=add4(regs[x],regs[y]);
   }
   result[i]=regs[14];
 }
}
extern "C" int vtree(const V*a,const V*b,const V*c,const V*d,const V*e,const V*f,const V*g,const V*h,V*y,const D*t,int m,int mode,cudaStream_t s){
 if(!t||!y||m<=0||m>1024*10000||m%1024||(uintptr_t(y)&15)||(uintptr_t(t)&7))return -1;
 Frag x{{a,b,c,d,e,f,g,h}};
 for(int j=0;j<8;j++)if(!x.ptr[j]||(uintptr_t(x.ptr[j])&15))return -2;
 int n=m/8;
 if(mode==1)replay<true><<<(n+255)/256,256,0,s>>>(x,y,t,n);
 else if(!mode)replay<false><<<(n+127)/128,128,0,s>>>(x,y,t,n);
 else return -3;
 return int(cudaPeekAtLastError());
}
