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
namespace exact68 {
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
template<int S,int V>
__device__ __forceinline__ void emit(float4 acc,float*temp,int t,int warp,int lane,int n,int m,int tile,bf*y){
    temp[warp*128+lane]=acc.x;temp[warp*128+lane+32]=acc.y;
    temp[warp*128+lane+64]=acc.z;temp[warp*128+lane+96]=acc.w;
    __syncthreads();
    if(t<128){
        const int r=(V&1)?t/16:2*(lane&3)+((t>>5)&1);
        const int col=(V&1)?(t&15):(lane>>2)+(t>>6)*8;
        const int slot=(V&1)?((t&7)*4+(r>>1)+(r&1)*32+(t&8)*8):t;
        float total=0.f;
        #pragma unroll
        for(int i=0;i<S;i++)total+=temp[128*i+slot];
        if(r<m)y[r*n+tile*16+col]=__float2bfloat16_rn(total);
    }
}
// V controls final store, scale calculation, X multiply and 2-column tile.
// Duplicate FMAs are independent. Each sum follows the original warp order.
template<int S,int K,int V>
__global__ __launch_bounds__(32*S,1)
void layer(const bf*__restrict__ x,const uint4*__restrict__ w,const b*__restrict__ scales,
           bf*__restrict__ y,int m,int n){
    constexpr int KB=K/32;
    constexpr bool dual=(V&8)!=0;
    const int t=threadIdx.x,lane=t&31,warp=t>>5,row=lane>>2,col=lane&3;
    const int tile=blockIdx.x*(dual?2:1);
    auto f=make_float4(0,0,0,0),g=make_float4(0,0,0,0);
    #pragma unroll
    for(int j=0;j<(KB+S-1)/S;j++){
        const int p=j*S+warp;
        if(p<KB){
            uint4 a=w[(tile*KB+p)*32+lane],alt{};
            if constexpr(dual)alt=w[((tile+1)*KB+p)*32+lane];
            u scale=(V&16)?scales[(tile*KB+p)*16]:scales[(tile*KB+p)*16+row*2];
            u scale2=0;
            if constexpr(dual){
                if constexpr(V&32)scale2=scale;
                else scale2=scales[((tile+1)*KB+p)*16];
            }
            uint2 u0{},u1{};
            if(row<m){
                auto src=(const uint2*)(x+row*K+p*32)+col;
                u0=src[0];u1=src[4];
            }
            u e=exponent(u0,u1);
            u lo=__shfl_sync(0xffffffffu,e,col*8),hi=__shfl_sync(0xffffffffu,e,col*8+4);
            u a0=quant<V>(u0,e),a1=quant<V>(u1,e);
            apply<V>(f,outer(a,a0,a1),scale,lo,hi);
            if constexpr(dual)apply<V>(g,outer(alt,a0,a1),scale2,lo,hi);
        }
    }
    __shared__ float temp[S*128];
    emit<S,V>(f,temp,t,warp,lane,n,m,tile,y);
    if constexpr(dual){
        __syncthreads();
        emit<S,V>(g,temp,t,warp,lane,n,m,tile+1,y);
    }
}
// Full scale-input enumeration, including carrier extreme values.
__global__ void audit(int*diff){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<32768){
        u u0=(u)i;
        int a=max(105,int(u0>>7)-8+int((u0&127)>96));
        int b=int(max(113u,(u0+31u)>>7)-8u);
        if(a!=b)atomicAdd(diff,1);
    }
    if(i<111*144){
        const int a=i%111+23,b=i/111+105;
        if(__float_as_uint(exp2f(float(a+b-254)))!=((a+b-127u)<<23))atomicAdd(diff+1,1);
    }
}
template<int S,int K>int fire(const bf*x,const uint4*w,const b*ws,bf*y,int m,int n,int opt,cudaStream_t st){
    switch(opt){
#define RUN(v) case v:layer<S,K,v><<<n/((v&8)?32:16),S*32,0,st>>>(x,w,ws,y,m,n);break;
     RUN(0) RUN(1) RUN(2) RUN(3) RUN(6) RUN(7)
     RUN(8) RUN(10) RUN(11) RUN(14)
     RUN(16) RUN(18) RUN(19) RUN(22) RUN(26)
     RUN(56) RUN(58) RUN(59) RUN(62)
#undef RUN
     default:return -88;
    }
    return int(cudaPeekAtLastError());
}
}
extern "C" int audit68(int*diff,cudaStream_t st){
    exact68::audit<<<128,256,0,st>>>(diff);
    return int(cudaPeekAtLastError());
}
extern "C" int matrix68(const bf*x,const uint4*w,const b*ws,bf*y,int m,int k,int n,int opt,cudaStream_t st){
    if(!x||!w||!ws||!y||m<4||m>8)return -1;
#define SHAPE(s,k0,n0) if(k==k0&&n==n0)return exact68::fire<s,k0>(x,w,ws,y,m,n,opt,st);
    SHAPE(16,5120,1792) SHAPE(16,5120,576) SHAPE(8,1280,4096) SHAPE(8,1024,5120) SHAPE(4,288,5120)
#undef SHAPE
    return -2;
}
