// Independent read-address hints on Ada. Output consists only of eight
// valid expert IDs. No sampled words or target activations are modified.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
namespace hint80 {
using B=__nv_bfloat16;
using U=unsigned;
constexpr int K=5120,N=384;
__device__ __forceinline__ U pair80(U p){
    float2 x{__uint_as_float(p<<16)*64.f,__uint_as_float(p&0xffff0000u)*64.f};
    return U(__nv_cvt_float2_to_fp8x2(x,__NV_SATFINITE,__NV_E4M3));
}
__device__ __forceinline__ U cvt80(uint2 t){
    return pair80(t.x)|(pair80(t.y)<<16);
}
__device__ __forceinline__ float4 mma80(uint4 w,U x,U y,float4 c){
    float4 d;
    asm volatile(
     "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
     : "=f"(d.x),"=f"(d.y),"=f"(d.z),"=f"(d.w)
     : "r"(w.x),"r"(w.y),"r"(w.z),"r"(w.w),"r"(x),"r"(y),"f"(c.x),"f"(c.y),"f"(c.z),"f"(c.w));
    return d;
}
template<int S,int W>
__device__ __forceinline__ void raw(int bid,const B* __restrict__ x,const uint4* __restrict__ w,
                float* __restrict__ pieces,const int* __restrict__ on,int m){
    if(!*on)return;
    const int t=threadIdx.x,lane=t&31,warp=t>>5,r=lane>>2,j=lane&3,index=bid;
    const int tile=index%24,batch=index/24;
    float4 acc={0.f,0.f,0.f,0.f};
    #pragma unroll
    for(int z=0;z<(160+S*W-1)/(S*W);z++){
        const int k=warp+W*(batch+S*z);
        if(k<160){
            uint4 a=w[(tile*160+k)*32+lane];
            uint2 x0{},x1{};
            if(r<m){
                const uint2*in=(const uint2*)(x+r*K+k*32)+j;
                x0=in[0];x1=in[4];
            }
            acc=mma80(a,cvt80(x0),cvt80(x1),acc);
        }
    }
    __shared__ float s[W*128];
    s[warp*128+lane]=acc.x;s[warp*128+lane+32]=acc.y;
    s[warp*128+lane+64]=acc.z;s[warp*128+lane+96]=acc.w;
    __syncthreads();
    if(t<128){
        const int row=t/16,col=t&15;
        const int slot=(t&7)*4+(row>>1)+(row&1)*32+(t&8)*8;
        float v=0.f;
        #pragma unroll
        for(int q=0;q<W;q++)v+=s[q*128+slot];
        if(row<m)pieces[(batch*8+row)*N+tile*16+col]=v;
    }
}
__device__ __forceinline__ U ordered(float z,int expert){
    const U v=__float_as_uint(isfinite(z)?z:-1.e20f);
    const U key=(v&0x80000000u)?~v:(v^0x80000000u);
    return (key&0xfffffe00u)|U(511-expert);
}
__device__ __forceinline__ float transform(float x){
    const float t=x*.00390625f;
    return sqrtf(fmaxf(t,0.f)+__logf(1.f+__expf(-fabsf(t))));
}
template<int S,int How>
__global__ __launch_bounds__(384,1) void hints(const float*__restrict__ pieces,const float*__restrict__ bias,
           const int* __restrict__ past,const int* __restrict__ pri,const int* __restrict__ on,
           const int*__restrict__ old,int*__restrict__ output,int m,float blend){
    const int t=threadIdx.x;
    if(!*on){if(t<8)output[t]=old[t];return;}
    __shared__ U scratch[384];
    __shared__ float means[12*8];
    float acc[8]={};
    // Keep the arithmetic independent of the real router. Clipping and
    // rounding affect only which read hints are issued.
    #pragma unroll
    for(int j=0;j<S;j++){
        #pragma unroll
        for(int i=0;i<8;i++)if(i<m)acc[i]+=pieces[(j*8+i)*N+t];
    }
    float offset=bias[t],best=-1.e25f;
    if constexpr(How==0){
        #pragma unroll
        for(int i=0;i<8;i++)if(i<m)best=fmaxf(best,acc[i]);
        best=transform(best)+offset;
    }else if constexpr(How==1){
        // Cheap per-token centering by average across experts.
        #pragma unroll
        for(int i=0;i<8;i++){
            float z=acc[i];
            #pragma unroll
            for(int j=16;j>0;j>>=1)z+=__shfl_xor_sync(0xffffffffu,z,j);
            if((t&31)==0)means[i*12+(t>>5)]=z;
        }
        __syncthreads();
        #pragma unroll
        for(int i=0;i<8;i++)if(i<m){
            float center=0.f;
            #pragma unroll
            for(int j=0;j<12;j++)center+=means[i*12+j];
            best=fmaxf(best,transform(acc[i]-(center/384.f))+offset);
        }
    }
    best+=blend*float(3*past[t]+pri[t]);
    scratch[t]=ordered(best,t);
    __syncthreads();
    if(t<32){
        U a[12];
        #pragma unroll
        for(int j=0;j<12;j++)a[j]=scratch[t+32*j];
        #pragma unroll
        for(int i=0;i<8;i++){
            U v=0;
            #pragma unroll
            for(int j=0;j<12;j++)v=max(a[j],v);
            U hit=__reduce_max_sync(0xffffffffu,v);
            if(!t)output[i]=511-int(hit&511u);
            #pragma unroll
            for(int j=0;j<12;j++)if(a[j]==hit)a[j]=0;
        }
    }
}
}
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
__device__ __forceinline__ void layer(int bid,const bf*__restrict__ x,const uint4*__restrict__ w,const b*__restrict__ scales,
           bf*__restrict__ y,int m,int n){
    constexpr int KB=K/32;
    constexpr bool dual=(V&8)!=0;
    const int t=threadIdx.x,lane=t&31,warp=t>>5,row=lane>>2,col=lane&3;
    const int tile=bid*(dual?2:1);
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
}

// 56 blocks of 32 projection columns, 48 blocks of read hints.
// Split points and floating point operations in each projection are unchanged.
namespace co88 {
template<int ORDER>__global__ __launch_bounds__(512,1)
void twin(const bf* __restrict__ x,const uint4*__restrict__ w,const b*__restrict__ scales,bf*__restrict__ y,
    const bf* __restrict__ h,const uint4*__restrict__ pred, float*__restrict__ pieces,const int* __restrict__ on,
    int m){
    const int idx=blockIdx.x;
    bool regular;
    int id;
    if constexpr(ORDER==0){regular=idx<56; id=regular?idx:idx-56;}
    else if constexpr(ORDER==1){regular=idx>=48; id=regular?idx-48:idx;}
    else if constexpr(ORDER==2){regular=idx>=96||!(idx&1);id=idx<96?idx/2:idx-48;}
    else{regular=idx<8||(idx&1);id=idx<8?idx:(idx-8)/2+int(regular)*8;}
    if(regular)exact68::layer<16,5120,58>(id,x,w,scales,y,m,1792);
    else hint80::raw<2,16>(id,h,pred,pieces,on,m);
}
}
extern "C" int project88(const bf*x,const uint4*w,const b*scales,bf*y,
      const bf*h,const uint4*pred,float*pieces,const int*on,int m,int order,cudaStream_t st){
    if(!x||!w||!scales||!y||!h||!pred||!pieces||!on||m<4||m>8)return -1;
    #define T(o) case o:co88::twin<o><<<104,512,0,st>>>(x,w,scales,y,h,pred,pieces,on,m);break;
    switch(order){T(0) T(1) T(2) T(3) default:return -2;}
    #undef T
    return cudaPeekAtLastError();
}
extern "C" int finish88(const float*pieces,const float*bias,const int*past,const int*prior,
        const int*enabled,const int*old,int*out,int m,float blend,cudaStream_t st){
    if(!pieces||!bias||!past||!prior||!enabled||!old||!out||old==out||m<4||m>8||blend<0||blend>.25f)return -1;
    hint80::hints<2,0><<<1,384,0,st>>>(pieces,bias,past,prior,enabled,old,out,m,blend);
    return cudaPeekAtLastError();
}
