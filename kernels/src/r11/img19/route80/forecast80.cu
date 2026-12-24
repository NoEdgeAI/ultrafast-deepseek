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
__global__ __launch_bounds__(W*32,1) void raw(const B* __restrict__ x,const uint4* __restrict__ w,
                float* __restrict__ pieces,const int* __restrict__ on,int m){
    if(!*on)return;
    const int t=threadIdx.x,lane=t&31,warp=t>>5,r=lane>>2,j=lane&3,index=blockIdx.x;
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
extern "C" int forecast80(const __nv_bfloat16*x,const uint4*w,float*pieces,const float*bias,
        const int*past,const int*prior,const int*enabled,const int*old,int*out,
        int m,int mode,float blend,cudaStream_t stream){
    if(!x||!w||!pieces||!bias||!past||!prior||!enabled||!old||!out||old==out||m<4||m>8||
       (uintptr_t(x)&7u)||(uintptr_t(w)&15u)||!(0.f<=blend&&blend<=.25f)||mode<0||mode>=32)return -7;
    #define WORK(S,W) {hint80::raw<S,W><<<24*S,32*W,0,stream>>>(x,w,pieces,enabled,m); \
        if(mode>=16)hint80::hints<S,1><<<1,384,0,stream>>>(pieces,bias,past,prior,enabled,old,out,m,blend);\
        else hint80::hints<S,0><<<1,384,0,stream>>>(pieces,bias,past,prior,enabled,old,out,m,blend);}
    switch(mode&15){
        case 0:WORK(1,8);break;case 1:WORK(2,8);break;case 2:WORK(3,8);break;
        case 3:WORK(4,8);break;case 4:WORK(5,8);break;case 5:WORK(6,8);break;
        case 6:WORK(8,8);break;case 7:WORK(5,4);break;case 8:WORK(6,4);break;
        case 9:WORK(8,4);break;case 10:WORK(10,4);break;case 11:WORK(12,4);break;
        case 12:WORK(2,16);break;case 13:WORK(3,16);break;case 14:WORK(4,16);break;
        case 15:WORK(5,16);break;default:return -1;
    }
    #undef WORK
    return int(cudaPeekAtLastError());
}
