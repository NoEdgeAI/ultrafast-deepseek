// SM89: evaluate split maps on deterministic, synthetic data. This file is
// never imported by the inference worker. Raw FP32 warp products are kept
// for testing possible reductions, without approximating BF16 rounding.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
__device__ __forceinline__ float4 mm(uint4 a,unsigned b0,unsigned b1,float4 v) {
    float4 z;
    asm volatile (
    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
    : "=f"(z.x),"=f"(z.y),"=f"(z.z),"=f"(z.w)
    : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1),
      "f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w));
    return z;
}
__global__ void split(const unsigned* __restrict__ x,const uint4* __restrict__ w,
                      const int* __restrict__ indices, float* __restrict__ out,int m,int n,int k,int slots,int parts){
    int tx=threadIdx.x,g=tx>>2,t=tx&3;
    int tile=blockIdx.x,p=blockIdx.y,test=blockIdx.z;
    int dest=test*parts+p;
    int row0=tile*16+g;
    float4 a={0.f,0.f,0.f,0.f};
    const int* sequence=indices+dest*slots;
    #pragma unroll 1
    for(int i=0;i<slots;i++){
        int j=sequence[i];
        if(j<0)break;
        uint4 packed=w[(tile*k+j)*32+tx];
        int src=(g*k+j)*8+t;
        unsigned v=g<m?x[src]:0,b=g<m?x[src+4]:0;
        a=mm(packed,v,b,a);
    }
    int col=t*2;
    if(col<m){
        out[(dest*m+col)*n+row0]=a.x;
        out[(dest*m+col)*n+row0+8]=a.z;
    }
    if(col+1<m){
        out[(dest*m+col+1)*n+row0]=a.y;
        out[(dest*m+col+1)*n+row0+8]=a.w;
    }
}
extern "C" int evalparts(const void*x,const void*w,const int*seq,float*out,
              int m,int n,int k,int runs,int parts,int slots,cudaStream_t st){
    if(!x||!w||!seq||!out||m<1||m>8||n%16||k%16||runs<1||runs>2048||parts<1||parts>32||slots<1)return -1;
    split<<<dim3(n/16,parts,runs),32,0,st>>>((const unsigned*)x,(const uint4*)w,seq,out,m,n,k/16,slots,parts);
    return int(cudaPeekAtLastError());
}
