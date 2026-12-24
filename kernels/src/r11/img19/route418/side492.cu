// Alternate narrow index projection, fixed SM89 M=2..8, K=5120, N=32.
// One exact K16 accumulator chain per result. Only change the operand
// layout, preload strategy and warp assignment. Each CTA owns 8 columns.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace side492{
using U=unsigned;
using B=__nv_bfloat16;
__device__ __forceinline__ void mul(float4& v,U l,U h,uint2 b){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%4,%5,%5},{%6,%7},{%0,%1,%2,%3};"
        : "+f"(v.x),"+f"(v.y),"+f"(v.z),"+f"(v.w)
        : "r"(l),"r"(h),"r"(b.x),"r"(b.y));
}
__device__ __forceinline__ void finish(float4 v,B*dst,int m,int g,int z){
    if(g<m){
        __nv_bfloat162 value=__floats2bfloat162_rn(v.x,v.y);
        *reinterpret_cast<__nv_bfloat162*>(dst+g*32+blockIdx.x*8+z*2)=value;
    }
}
template<int UNROLL>
__global__ void striped(const U* __restrict__ x,const uint2* __restrict__ w,
                        B* __restrict__ dst,int m){
    const int lane=threadIdx.x,g=lane/4,z=lane%4;
    auto*base=x+(g<m?g:0)*2560+z;
    auto*weight=w+blockIdx.x*320*32+lane;
    float4 acc={};
    #pragma unroll 1
    for(int i=0;i<320;i+=UNROLL){
        uint2 r[UNROLL];U a[UNROLL],b[UNROLL];
        #pragma unroll
        for(int j=0;j<UNROLL;j++){
            r[j]=weight[(i+j)*32];a[j]=base[(i+j)*8];b[j]=base[(i+j)*8+4];
        }
        #pragma unroll
        for(int j=0;j<UNROLL;j++)mul(acc,a[j],b[j],r[j]);
    }
    finish(acc,dst,m,g,z);
}
__device__ __forceinline__ void cp(void*d,const void*s){
    U a=__cvta_generic_to_shared(d);
    asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(a),"l"(s):"memory");
}
template<int GROUP,int NT,int X>
__device__ __forceinline__ void prior(const U*x,const uint2*w,int j,int m,U*buf){
    const int t=threadIdx.x;
    auto *dst=(uint4*)buf;
    auto *src=(const uint4*)w+(blockIdx.x*320+j*GROUP)*16;
    #pragma unroll
    for(int k=t;k<GROUP*16;k+=NT)cp(dst+k,src+k);
    if constexpr(X){
        #pragma unroll
        for(int k=t;k<GROUP*16;k+=NT){
            int row=k/(GROUP*2),col=k%(GROUP*2);
            cp(dst+GROUP*16+k,(const uint4*)x+(row<m?row:0)*640+j*GROUP*2+col);
        }
    }
}
template<int GROUP,int NT,int X,int R>
__global__ void conveyor(const U* __restrict__ x,const uint2* __restrict__ w,B* __restrict__ dst,int m){
    constexpr int I=320/GROUP,S=GROUP*64*(1+X);
    static_assert(320%GROUP==0&&R*S<=12288);
    __shared__ __align__(16) U page[R][S];
    const int t=threadIdx.x,g=t/4,f=t%4;
    float4 acc={};
    #pragma unroll
    for(int i=0;i<R-1;i++){
        prior<GROUP,NT,X>(x,w,i,m,page[i]);
        asm volatile("cp.async.commit_group;":::"memory");
    }
    #pragma unroll 1
    for(int i=0;i<I;i++){
        if(i+R-1<I)prior<GROUP,NT,X>(x,w,i+R-1,m,page[(i+R-1)%R]);
        asm volatile("cp.async.commit_group;":::"memory");
        asm volatile("cp.async.wait_group %0;"::"n"(R-1):"memory");
        __syncthreads();
        if(t<32){
            const U*base=page[i%R];
            const uint2*right=(const uint2*)base;
            const U*left;
            if constexpr(X)left=base+GROUP*64+g*GROUP*8+f;
            else left=x+(g<m?g:0)*2560+i*GROUP*8+f;
            #pragma unroll
            for(int j=0;j<GROUP;j++)mul(acc,left[j*8],left[j*8+4],right[j*32+t]);
        }
        __syncthreads();
    }
    if(t<32)finish(acc,dst,m,g,f);
}
} // namespace side492
extern "C" int thin492(const unsigned*x,const uint2*w,__nv_bfloat16*dst,int m,int mode,cudaStream_t stream){
    if(!x||!w||!dst||(uintptr_t(x)|uintptr_t(w)|uintptr_t(dst))%16||unsigned(m-2)>6u)return -1;
    using namespace side492;
    #define REG(K,U) case K: striped<U><<<4,32,0,stream>>>(x,w,dst,m);break
    #define COPY(K,G,T,X,R) case K: conveyor<G,T,X,R><<<4,T,0,stream>>>(x,w,dst,m);break
    switch(mode){
        REG(0,8);REG(1,16);REG(2,20);REG(3,32);REG(4,40);
        COPY(5,32,128,0,2); COPY(6,32,128,1,2); COPY(7,32,128,1,3);
        COPY(8,32,256,1,2); COPY(9,32,256,1,3); COPY(10,32,256,0,3);
        COPY(11,20,128,1,3);COPY(12,16,128,1,4);COPY(13,16,256,1,5);
        COPY(14,40,128,1,2);COPY(15,40,256,1,2);COPY(16,40,256,0,4);
        COPY(17,64,256,0,2);COPY(18,64,256,0,3);
        default:return -2;
    }
    return int(cudaPeekAtLastError());
}
