// Exact K32 MXFP8 small-matrix experiments for the 1214 SM89 checkpoint.
// Preconditions: activation dtype BF16, finite weights, identical E8M0
// scale for the 16 local N rows of a tile, 23<=scale<=133 (checked).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math.h>
using bf=__nv_bfloat16;
using bf2=__nv_bfloat162;
using u=uint32_t;
using b=uint8_t;
namespace exact122 {
__device__ __forceinline__ float4 outer(uint4 a,u x,u y){
    float4 f;
    asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
     : "=f"(f.x),"=f"(f.y),"=f"(f.z),"=f"(f.w)
     : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(x),"r"(y),"f"(0.f));
    return f;
}
__device__ __forceinline__ u exponent(uint2 a,uint2 b){
    const u k=0x7fff7fffu;
    u p=__vmaxu2(a.x&k,a.y&k);
    u q=__vmaxu2(b.x&k,b.y&k);
    u both=__vmaxu2(p,q);
    u z=max(both&65535u,both>>16);
    z=max(z,__shfl_xor_sync(0xffffffffu,z,1));
    z=max(z,__shfl_xor_sync(0xffffffffu,z,2));
    return max(113u,((z+31u)>>7))-8;
}
template<int V>__device__ __forceinline__ u cvt(u x,u exp){
    float2 f;
    if constexpr(V&4){
        bf2 t=*reinterpret_cast<bf2*>(&x);
        u k=((254u-exp)<<7)*65537u;
        bf2 mult=*reinterpret_cast<bf2*>(&k);
        f=__bfloat1622float2(__hmul2(t,mult));
    }else{
        const float inv=__uint_as_float((254u-exp)<<23);
        f.x=__uint_as_float(x<<16)*inv;
        f.y=__uint_as_float(x&0xffff0000u)*inv;
    }
    return (u)__nv_cvt_float2_to_fp8x2(f,__NV_SATFINITE,__NV_E4M3);
}
template<int V>__device__ __forceinline__ u quant(uint2 a,u exp){
    return cvt<V>(a.x,exp)|(cvt<V>(a.y,exp)<<16);
}
template<int V>__device__ __forceinline__ void apply(float4&acc,float4 dot,u w,u e,u f){
    // A valid scale pair yields a normal power of 2 on the whole
    // activation exponent range [105,248]. No special case is omitted.
    float sx,sy;
    if constexpr(V&2){
        sx=__uint_as_float(((w+e)-127u)<<23);
        sy=__uint_as_float(((w+f)-127u)<<23);
    }else{
        sx=exp2f(float(int(w+e)-254));
        sy=exp2f(float(int(w+f)-254));
    }
    acc.x+=dot.x*sx;
    acc.y+=dot.y*sy;
    acc.z+=dot.z*sx;
    acc.w+=dot.w*sy;
}
// Exact BF16 attention LoRA epilogue with an additional reusable MXFP8
// operand. Same eight BF16 partial roundings and sequential FP32 sums.
// Assumes the same verified output weight scales as the SM89 MXFP8 path.
template<bool Copy,int Style>
__global__ __launch_bounds__(64)
void mergedA(const float4* __restrict__ partial,bf* __restrict__ y,
             uint4* __restrict__ metadata,int m){
    __shared__ __align__(16) bf visible[8*(Style==1?40:32)];
    constexpr int pitch=Style==1?40:32;
    int t=threadIdx.x,lane=t&31,p=blockIdx.x;
    int row=(lane&3)*2,col=(t>>5)*16+(lane>>2);
    const float4*src=partial+(p*2+t/32)*256+lane;
    float4 v={};
    #pragma unroll
    for(int i=0;i<8;i++){
        float4 x=src[i*32];
        auto a=__bfloat1622float2(__floats2bfloat162_rn(x.x,x.y));
        auto b=__bfloat1622float2(__floats2bfloat162_rn(x.z,x.w));
        v.x=__fadd_rn(v.x,a.x);v.y=__fadd_rn(v.y,a.y);
        v.z=__fadd_rn(v.z,b.x);v.w=__fadd_rn(v.w,b.y);
    }
    bf z0=__float2bfloat16_rn(v.x),z1=__float2bfloat16_rn(v.y);
    bf z2=__float2bfloat16_rn(v.z),z3=__float2bfloat16_rn(v.w);
    bf* buffer=visible+pitch*row+col;
    buffer[0]=z0;buffer[pitch]=z1;buffer[8]=z2;buffer[8+pitch]=z3;
    if constexpr(Copy){
        if(row<m){y[row*1024+p*32+col]=z0;y[row*1024+p*32+col+8]=z2;}
        if(row+1<m){y[(row+1)*1024+p*32+col]=z1;y[(row+1)*1024+p*32+col+8]=z3;}
    }
    __syncthreads();
    if(t<32){
        uint2 x0={},x1={};
        if((lane>>2)<m){
            auto at=reinterpret_cast<const uint2*>(visible+pitch*(lane>>2))+(lane&3);
            x0=at[0];x1=at[4];
        }
        u exp=exponent(x0,x1);
        u lo=__shfl_sync(0xffffffffu,exp,(lane&3)*8);
        u hi=__shfl_sync(0xffffffffu,exp,(lane&3)*8+4);
        metadata[p*32+lane]=make_uint4(quant<2>(x0,exp),quant<2>(x1,exp),lo,hi);
    }
}
template<int T,int Way>
__global__ __launch_bounds__(256)
void preparedB(const uint4* __restrict__ meta,const uint4* __restrict__ w,
               const b* __restrict__ sc,bf* __restrict__ y,int m){
    constexpr int K=1024,KB=32,N=5120,S=8;
    const int t=threadIdx.x,l=t%32,wp=t>>5,z=blockIdx.x*T;
    float4 sums[T]={};
    #pragma unroll
    for(int q=0;q<4;q++){
        int p=q*8+wp;
        auto a=meta[p*32+l];
        u sf[(T+1)/2];
        #pragma unroll
        for(int i=0;i<T;i++){
            int at=(z+i)*KB+p;
            if(!(i&1))sf[i/2]=sc[at*16];
            uint4 block=w[at*32+l];
            apply<2>(sums[i],outer(block,a.x,a.y),sf[i/2],a.z,a.w);
        }
    }
    __shared__ __align__(16) float tmp[128*S*T];
    #pragma unroll
    for(int i=0;i<T;i++){
        int offset=(i*S+wp)*128;
        if constexpr(Way==2){
            reinterpret_cast<float4*>(tmp+offset)[l]=sums[i];
        }else{
            tmp[offset+l]=sums[i].x;tmp[offset+l+32]=sums[i].y;
            tmp[offset+l+64]=sums[i].z;tmp[offset+l+96]=sums[i].w;
        }
    }
    __syncthreads();
    if constexpr(Way==2){
        if(wp<T){
            float4 acc={};
            #pragma unroll
            for(int i=0;i<8;i++){
                auto v=reinterpret_cast<const float4*>(tmp+128*(wp*S+i))[l];
                acc.x+=v.x;acc.y+=v.y;acc.z+=v.z;acc.w+=v.w;
            }
            int row=2*(l&3),col=(z+wp)*16+(l>>2);
            if(row<m){y[row*N+col]=__float2bfloat16_rn(acc.x);y[row*N+col+8]=__float2bfloat16_rn(acc.z);}
            if(row+1<m){y[(row+1)*N+col]=__float2bfloat16_rn(acc.y);y[(row+1)*N+col+8]=__float2bfloat16_rn(acc.w);}
        }
    }else{
        for(int v=t;v<128*T;v+=256){
            int tile=v>>7,off=v&127;
            int r=2*(l&3)+((v>>5)&1),c=(l>>2)+(off>>6)*8;
            if constexpr(Way==1){
                r=(v>>4)&7;c=v&15;
                off=(v&7)*4+(r>>1)+(r&1)*32+(v&8)*8;
            }
            if(r<m){
                float s=0.f;
                #pragma unroll
                for(int i=0;i<8;i++)s+=tmp[(tile*8+i)*128+off];
                y[r*N+(z+tile)*16+c]=__float2bfloat16_rn(s);
            }
        }
    }
}
}
extern "C" int pair122(const float4* part,bf* y,uint4* meta,const uint4*w,const b*sc,bf*out,int m,int code,cudaStream_t st){
    if(!part||!y||!meta||!w||!sc||!out||m<4||m>8||uintptr_t(part)%16||uintptr_t(meta)%16||uintptr_t(w)%16||
       uintptr_t(out)%2||uintptr_t(y)%2||code<0||code>199)return -1;
    int style=code/100;
    int type=code%100;
    if(style==0)exact122::mergedA<true,0><<<32,64,0,st>>>(part,y,meta,m);
    else exact122::mergedA<true,1><<<32,64,0,st>>>(part,y,meta,m);
    if(int err=int(cudaPeekAtLastError()))return err;
    #define RUN(S,A) case S*10+A:exact122::preparedB<S,A><<<320/S,256,0,st>>>(meta,w,sc,out,m);break
    switch(type){
        RUN(1,0);RUN(1,1);RUN(1,2);RUN(2,0);RUN(2,1);RUN(2,2);RUN(4,0);RUN(4,1);RUN(4,2);
        default:return -2;
    }
    #undef RUN
    return int(cudaPeekAtLastError());
}
