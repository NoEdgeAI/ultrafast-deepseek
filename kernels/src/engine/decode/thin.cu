// Fixed-shape BF16 index score. Use the same K16 accumulation chain as
// cublasLt's lean decode GEMM. Globally coalesce prepacked weights.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
using bf=__nv_bfloat16;
__device__ __forceinline__ void mm(float4& r,uint4 v,unsigned u,unsigned t){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(r.x),"+f"(r.y),"+f"(r.z),"+f"(r.w)
      : "r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w),"r"(u),"r"(t));
}
__device__ __forceinline__ void write32(float4 a,bf* dest,int m,int g,int k){
    const int r=k*2;
    const int j=blockIdx.x*16+g;
    if(r<m){dest[r*32+j]=__float2bfloat16_rn(a.x);dest[r*32+j+8]=__float2bfloat16_rn(a.z);}
    if(r+1<m){dest[(r+1)*32+j]=__float2bfloat16_rn(a.y);dest[(r+1)*32+j+8]=__float2bfloat16_rn(a.w);}
}
template<int CHUNKS>
__global__ void direct(const unsigned* __restrict__ x,const uint4* __restrict__ b,bf* dest,int m){
    const int t=threadIdx.x,g=t>>2,f=t&3;
    float4 v={0,0,0,0};
    #pragma unroll 1
    for(int i=0;i<320;i+=CHUNKS){
        uint4 a[CHUNKS];unsigned l[CHUNKS],h[CHUNKS];
        #pragma unroll
        for(int k=0;k<CHUNKS;k++){
            a[k]=b[(blockIdx.x*320+i+k)*32+t];
            l[k]=x[((g<m?g:0)*320+i+k)*8+f];
            h[k]=x[((g<m?g:0)*320+i+k)*8+f+4];
        }
        #pragma unroll
        for(int k=0;k<CHUNKS;k++)mm(v,a[k],l[k],h[k]);
    }
    write32(v,dest,m,g,f);
}
__device__ __forceinline__ void copy128(void* dst,const void* src){
   unsigned d=__cvta_generic_to_shared(dst);
   asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(d),"l"(src));
}
template<int GROUPS,int NT>
__global__ void staged(const unsigned* __restrict__ x,const uint4* __restrict__ b,bf* __restrict__ dest,int m){
   constexpr int NV=GROUPS*32;
   int t=threadIdx.x,g=t>>2,f=t&3;
   __shared__ uint4 buf[2][NV];
   float4 v={0,0,0,0};
   #pragma unroll
   for(int j=t;j<NV;j+=NT)copy128(buf[0]+j,b+blockIdx.x*320*32+j);
   asm volatile("cp.async.commit_group;");
   #pragma unroll 1
   for(int i=0;i<320/GROUPS;i++){
      int stage=i%2;
      if(i+1<320/GROUPS){
         #pragma unroll
         for(int k=t;k<NV;k+=NT)copy128(buf[1-stage]+k,b+(blockIdx.x*320+(i+1)*GROUPS)*32+k);
      }
      asm volatile("cp.async.commit_group;");
      asm volatile("cp.async.wait_group 1;");
      __syncthreads();
      if(t<32){
        #pragma unroll
        for(int j=0;j<GROUPS;j++){
            uint4 q=buf[stage][j*32+t];
            auto* src=x+((g<m?g:0)*320+i*GROUPS+j)*8+f;
            unsigned lo=src[0],hi=src[4];
            mm(v,q,lo,hi);
        }
      }
      __syncthreads();
   }
   if(t<32)write32(v,dest,m,g,f);
}
extern "C" int thin(const unsigned* x,const uint4* w,bf*y,int m,int mode,cudaStream_t st){
    if(m<1||m>8)return -1;
    #define DIR(U) case U: direct<U><<<2,32,0,st>>>(x,w,y,m);break
    #define S(K,T) case (K*1000+T):staged<K,T><<<2,T,0,st>>>(x,w,y,m);break
    switch(mode){
      DIR(4);DIR(8);DIR(10);DIR(16);DIR(20);DIR(32);DIR(40);
      S(8,128);S(16,128);S(20,128);S(16,256);S(32,128);S(32,256);
      default:return -2;
    }
    return int(cudaPeekAtLastError());
}
