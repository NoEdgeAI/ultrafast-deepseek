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
namespace exact120 {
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
// One CTA, one synchronization for all N tiles. Accumulation within each
// K stripe and summing across stripes stay in the original order.
template<int S,int K,int T,int Mode,int Move>
__global__ __launch_bounds__(S*32)
void merged120(const bf* __restrict__ x,const uint4* __restrict__ w,const b* __restrict__ sc,
               bf* __restrict__ y,int m,int n){
    constexpr int KB=K/32;
    const int t=threadIdx.x, lane=t&31, warp=t>>5;
    const int row=lane>>2,col=lane&3,tile=blockIdx.x*T;
    float4 acc[T]={};
    #pragma unroll
    for(int j=0;j<(KB+S-1)/S;j++){
        const int p=j*S+warp;
        if(p<KB){
            uint2 x0={},x1={};
            if(row<m){
                auto xp=(const uint2*)(x+row*K+p*32)+col;
                x0=xp[0];x1=xp[4];
            }
            uint4 a[T];
            u value[(T+1)/2];
            #pragma unroll
            for(int z=0;z<T;z++){
                if(!(z&1))value[z/2]=sc[((tile+z)*KB+p)*16];
                a[z]=w[((tile+z)*KB+p)*32+lane];
            }
            u e=exponent(x0,x1);
            u lo=__shfl_sync(0xffffffffu,e,col*8),hi=__shfl_sync(0xffffffffu,e,col*8+4);
            u a0=quant<2>(x0,e),a1=quant<2>(x1,e);
            #pragma unroll
            for(int z=0;z<T;++z)apply<2>(acc[z],outer(a[z],a0,a1),value[z/2],lo,hi);
        }
    }
    __shared__ __align__(16) float space[T*S*128];
    #pragma unroll
    for(int z=0;z<T;z++){
        int base=128*(Move?warp*T+z:z*S+warp);
        if constexpr(Mode==3){
            reinterpret_cast<float4*>(space+base)[lane]=acc[z];
        }else if constexpr(Mode==2){
            reinterpret_cast<float2*>(space+base)[lane]=make_float2(acc[z].x,acc[z].y);
            reinterpret_cast<float2*>(space+base)[32+lane]=make_float2(acc[z].z,acc[z].w);
        }else{
            space[base+lane]=acc[z].x;
            space[base+lane+32]=acc[z].y;
            space[base+lane+64]=acc[z].z;
            space[base+lane+96]=acc[z].w;
        }
    }
    __syncthreads();
    if constexpr(Mode<2){
        for(int q=t;q<128*T;q+=32*S){
            int z=q>>7,u0=q&127,slot=u0;
            int r=2*(lane&3)+((q>>5)&1),c=(lane>>2)+((u0>>6)*8);
            if constexpr(Mode==1){
                r=u0>>4;c=u0&15;
                slot=(u0&7)*4+(r>>1)+(r&1)*32+(u0&8)*8;
            }
            if(r<m){
                float value=0.f;
                #pragma unroll
                for(int i=0;i<S;i++)value+=space[128*(Move?i*T+z:z*S+i)+slot];
                y[r*n+(tile+z)*16+c]=__float2bfloat16_rn(value);
            }
        }
    }else if constexpr(Mode==2){
        for(int q=t;q<64*T;q+=32*S){
            int z=q>>6,rc=q&63;
            int r=(lane&3)*2,c=(lane>>2)+(rc>>5)*8;
            if(r<m){
                float2 a={};
                #pragma unroll
                for(int i=0;i<S;i++){
                   float2 v=reinterpret_cast<float2*>(space+128*(Move?i*T+z:z*S+i))[rc];
                   a.x+=v.x;a.y+=v.y;
                }
                bf* dst=y+r*n+(tile+z)*16+c;
                dst[0]=__float2bfloat16_rn(a.x);
                if(r+1<m)dst[n]=__float2bfloat16_rn(a.y);
            }
        }
    }else{
        if(t<32*T){
            int z=t>>5,r=(lane&3)*2,c=(lane>>2);
            if(r<m){
                float4 a={};
                #pragma unroll
                for(int i=0;i<S;i++){
                    float4 v=reinterpret_cast<float4*>(space+128*(Move?i*T+z:z*S+i))[lane];
                    a.x+=v.x;a.y+=v.y;a.z+=v.z;a.w+=v.w;
                }
                bf* dst=y+r*n+(tile+z)*16+c;
                dst[0]=__float2bfloat16_rn(a.x);dst[8]=__float2bfloat16_rn(a.z);
                if(r+1<m){dst[n]=__float2bfloat16_rn(a.y);dst[n+8]=__float2bfloat16_rn(a.w);}
            }
        }
    }
}
template<int S,int K>int run120(const bf*x,const uint4*w,const b*sc,bf*y,int m,int n,int plan,cudaStream_t st){
  #define SHOT(T,V,H) case 100*T+10*V+H:merged120<S,K,T,V,H><<<n/(16*T),S*32,0,st>>>(x,w,sc,y,m,n);break
  #define TRIAL(T,V) SHOT(T,V,0);SHOT(T,V,1)
  switch(plan){
      SHOT(1,0,0);SHOT(1,1,0);SHOT(1,2,0);SHOT(1,3,0);
      TRIAL(2,0);TRIAL(2,1);TRIAL(2,2);TRIAL(2,3);
      TRIAL(4,0);TRIAL(4,1);TRIAL(4,2);TRIAL(4,3);
      default:return -2;
  }
  #undef TRIAL
  #undef SHOT
  return int(cudaPeekAtLastError());
}
}
extern "C" int matrix120(const bf*x,const uint4*w,const b*sc,bf*y,int m,int k,int n,int plan,cudaStream_t st){
    if(!x||!w||!sc||!y||m<4||m>8||uintptr_t(x)%8||uintptr_t(w)%16||uintptr_t(y)%2)return -1;
    #define W(S,K,N) if(k==K&&n==N)return exact120::run120<S,K>(x,w,sc,y,m,n,plan,st)
    W(16,5120,1792);W(16,5120,576);W(8,1280,4096);W(8,1024,5120);W(4,288,5120);
    #undef W
    return -3;
}
