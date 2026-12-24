// SM89 per-group exact projection. Reuse a packed W fragment for one or two sets of 8 activations.
// Packed layout is the same as libmx.so. The reference uses sequential split summation.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
using bf=__nv_bfloat16;
__device__ __forceinline__ float4 mul(uint4 a,unsigned b0,unsigned b1) {
    float4 d;float z=0.f;
    asm volatile(
     "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
     : "=f"(d.x),"=f"(d.y),"=f"(d.z),"=f"(d.w)
     : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1),"f"(z));
    return d;
}
struct Frag{unsigned a,b,scale;};
template<bool Q>
__device__ __forceinline__ Frag act(const uint8_t* x,const uint8_t* xs,int lanes,int m,int row,int k,int tid) {
    Frag f;
    if constexpr(Q){
        uint2 b[2]={{0,0},{0,0}};
        if(row<m){
          const auto* src=(const uint2*)((const bf*)x+row*lanes*32+k*32)+tid;
          b[0]=src[0];b[1]=src[4];
        }
        unsigned peak=0;
        #pragma unroll
        for(int j=0;j<8;j++)peak=max(peak,unsigned(reinterpret_cast<unsigned short*>(b)[j])&0x7fffu);
        peak=max(peak,__shfl_xor_sync(~0u,peak,1));
        peak=max(peak,__shfl_xor_sync(~0u,peak,2));
        int se=max(105,int(peak>>7)-8+int((peak&127)>96));
        float inverse=__int_as_float((254-se)<<23);
        unsigned short v[4];
        #pragma unroll
        for(int j=0;j<4;j++){
           float2 p=__bfloat1622float2(reinterpret_cast<__nv_bfloat162*>(b)[j]);
           p.x*=inverse;p.y*=inverse;
           v[j]=__nv_cvt_float2_to_fp8x2(p,__NV_SATFINITE,__NV_E4M3);
        }
        f.a=unsigned(v[0])|(unsigned(v[1])<<16);
        f.b=unsigned(v[2])|(unsigned(v[3])<<16);f.scale=se;
    }else{
        auto* src=(const uint32_t*)(x+row*lanes*32+k*32)+tid;
        f.a=row<m?src[0]:0;f.b=row<m?src[4]:0;
        f.scale=row<m?xs[row*lanes+k]:127;
    }
    return f;
}
__device__ __forceinline__ void inc(float4 &acc,float4 y,int l,int h,int a,int b){
    acc.x+=y.x*exp2f(float(a+l-254));acc.y+=y.y*exp2f(float(b+l-254));
    acc.z+=y.z*exp2f(float(a+h-254));acc.w+=y.w*exp2f(float(b+h-254));
}
// TP8 output shard of the draft conditioning projection, K=15360.
// Match the original two K streams (even, odd), with exactly ordered
// accumulation after each group of 32 columns. Parallelize the 480
// independent products and gather the terms in shared memory.
template<int W, int R, bool INLINE, bool USE_SCALES>
__global__ __launch_bounds__(32*W,1)
void project(const uint8_t* __restrict__ x,const uint8_t* __restrict__ xs,
             const uint4* __restrict__ wg,const uint16_t* __restrict__ sw,
             bf* __restrict__ out,int m,int n) {
    constexpr int KB=480;
    static_assert(KB%(W*R)==0 && W%2==0);
    int t=threadIdx.x,u=t>>5,l=t&31,g=l>>2,tid=l&3;
    int tile=blockIdx.x;
    auto* w=wg+tile*KB*32+l;
    auto* s=sw+tile*KB*8+g;
    __shared__ float buf[R*W][128];
    float sum=0.f;
    #pragma unroll 1
    for(int i=0;i<KB;i+=W*R){
        #pragma unroll
        for(int j=0;j<R;j++) {
            int k=i+j*W+u;
            auto a=w[k*32];
            unsigned scale=s[k*8];
            auto b=act<INLINE>(x,xs,KB,m,g,k,tid);
            auto y=mul(a,b.a,b.b);
            int lo=__shfl_sync(~0u,b.scale,tid*8),hi=__shfl_sync(~0u,b.scale,tid*8+4);
            int x0=scale&255,x1=scale>>8;
            if constexpr(USE_SCALES) {
                y.x*=exp2f(float(x0+lo-254));y.y*=exp2f(float(x0+hi-254));
                y.z*=exp2f(float(x1+lo-254));y.w*=exp2f(float(x1+hi-254));
            }else{
                y.x*=__int_as_float((x0+lo-127)<<23);y.y*=__int_as_float((x0+hi-127)<<23);
                y.z*=__int_as_float((x1+lo-127)<<23);y.w*=__int_as_float((x1+hi-127)<<23);
            }
            buf[u+j*W][l]=y.x;buf[u+j*W][l+32]=y.y;
            buf[u+j*W][l+64]=y.z;buf[u+j*W][l+96]=y.w;
        }
        __syncthreads();
        if(t<256){
            #pragma unroll
            for(int j=0;j<R*W/2;j++)sum+=buf[2*j+(t>>7)][t&127];
        }
        __syncthreads();
    }
    if(t<256) buf[t>>7][t&127]=sum;
    __syncthreads();
    if(t<128){
        int row=tid*2+((t>>5)&1);
        int col=tile*16+g+(t>>6)*8;
        if(row<m)out[row*n+col]=__float2bfloat16_rn(buf[0][t]+buf[1][t]);
    }
}
#define LAUNCH(W,R,Q) project<W,R,Q,true><<<n/16,W*32,0,st>>>(x,xs,(const uint4*)w,(const uint16_t*)ws,(bf*)out,m,n)
#define GO(W,R) case ((W)*10+(R)): if(xs){LAUNCH(W,R,false);}else{LAUNCH(W,R,true);}break
extern "C" int project15360(const uint8_t*x,const uint8_t*xs,const uint8_t*w,const uint8_t*ws,void*out,int m,int n,int mode,cudaStream_t st){
    if(m<1||m>8||n%16)return -1;
    switch(mode){
        GO(8,1);GO(8,2);GO(8,4);GO(8,6);GO(8,10);
        GO(12,2);GO(12,4);GO(16,1);GO(16,2);GO(16,3);GO(16,5);
        GO(24,1);GO(24,2);GO(32,1);default:return -2;
    }
    return int(cudaPeekAtLastError());
}
