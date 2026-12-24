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
template<int S,bool Q,int M8,int N8>
__global__ __launch_bounds__(S*32,1)
void dual(const uint8_t* __restrict__ x,const uint8_t* __restrict__ xs,
          const uint4* __restrict__ wg,const uint16_t* __restrict__ sw,bf* __restrict__ out,int m,int n,int kg) {
    int t=threadIdx.x,u=t>>5,l=t&31,g=l>>2,tid=l&3;
    int ix=blockIdx.x;
    int tile=ix/(2/N8);
    int half=ix%(2/N8);
    auto* w=wg+(tile*kg+u)*32+l;
    auto* s=sw+(tile*kg+u)*8+g;
    constexpr int ACC=N8==1?1:M8;
    float4 acc[ACC]={};
    #pragma unroll 2
    for(int k=u;k<kg;k+=S){
        uint4 a=*w;int scale=*s;
        s+=8*S;w+=32*S;
        if constexpr(N8==1){
            Frag b=act<Q>(x,xs,kg,m,g,k,tid);
            Frag c={0,0,127};
            if constexpr(M8>1)c=act<Q>(x,xs,kg,m,g+8,k,tid);
            auto y=mul(make_uint4(b.a,c.a,b.b,c.b),half?a.y:a.x,half?a.w:a.z);
            int se=(scale>>(8*half))&255;
            int lo=__shfl_sync(~0u,se,tid*8),hi=__shfl_sync(~0u,se,tid*8+4);
            inc(acc[0],y,b.scale,c.scale,lo,hi);
        }else{
            #pragma unroll
            for(int r=0;r<M8;r++){
                auto p=act<Q>(x,xs,kg,m,g+8*r,k,tid);
                auto y=mul(a,p.a,p.b);
                unsigned lo=__shfl_sync(~0u,p.scale,tid*8),hi=__shfl_sync(~0u,p.scale,tid*8+4);
                inc(acc[r],y,scale&255,scale>>8,lo,hi);
            }
        }
    }
    __shared__ float stash[ACC][S][128];
    #pragma unroll
    for(int r=0;r<ACC;r++){
        stash[r][u][l]=acc[r].x;stash[r][u][l+32]=acc[r].y;
        stash[r][u][l+64]=acc[r].z;stash[r][u][l+96]=acc[r].w;
    }
    __syncthreads();
    for(int j=t;j<128*ACC;j+=blockDim.x){
        int part=j/128,entry=j%128;
        float v=0;
        #pragma unroll
        for(int i=0;i<S;i++)v+=stash[part][i][entry];
        int row=N8==1?g+(entry/64)*8:tid*2+((entry/32)&1)+part*8;
        int col=N8==1?8*ix+tid*2+((entry/32)&1):16*ix+g+(entry/64)*8;
        if(row<m)out[row*n+col]=__float2bfloat16_rn(v);
    }
}
#define GO(S,Q,M,N) dual<S,Q,M,N><<<n/(8*N),S*32,0,st>>>(x,xs,(const uint4*)w,(const uint16_t*)ws,(bf*)out,m,n,k/32)
#define P(S,Q,M) if(tile==1){GO(S,Q,M,1);}else{GO(S,Q,M,2);}
#define L(S,Q) if(m<=8){P(S,Q,1);}else{P(S,Q,2);}
#define X(S) case S: if(xs){L(S,false);}else{L(S,true);} break
extern "C" int wide(const uint8_t*x,const uint8_t*xs,const uint8_t*w,const uint8_t*ws,void*out,int m,int n,int k,int split,int tile,cudaStream_t st){
 if(m<1||m>16||n%16||k%32||tile<1||tile>2)return -1;
 switch(split){X(2);X(4);X(8);X(16);default:return -2;}
 return int(cudaPeekAtLastError());
}
