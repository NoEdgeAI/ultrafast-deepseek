#include "fold158.cuh"
// Experimental register path for the short MXFP4 gate/up projection.
// One logical task handles 64 output channels and all valid tokens for
// one routed expert. Each pair of warps mirrors the incumbent K partition.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
namespace up158 {
using U=unsigned;
using BF=__nv_bfloat16;
using Pair=__nv_bfloat162;
__device__ __forceinline__ float4 mma(uint4 a,uint2 b,float4 c){
    float4 y;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        :"=f"(y.x),"=f"(y.y),"=f"(y.z),"=f"(y.w)
        :"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y),
         "f"(c.x),"f"(c.y),"f"(c.z),"f"(c.w));
    return y;
}
__device__ __forceinline__ U mul(U a,U b){
    Pair y=__hmul2(*reinterpret_cast<Pair*>(&a),*reinterpret_cast<Pair*>(&b));
    return *reinterpret_cast<U*>(&y);
}
template<int T>__device__ __forceinline__ U lift(U v,U exp){
    // Nibbles 12..15 and 28..31 are signed E2M1. The nonzero
    // E8M0 exponent is encoded as one nibble above 112.
    const U sign=v&0x80008000u, q=(v&0x70007000u)>>6;
    if constexpr(T==0){
        const U z=mul(sign|q,0x7e807e80u);
        return mul(z,exp);
    } else {
        // BF16 subnormal × one prebiased power-of-two. The two factors
        // in the original are powers of two; zero stays a signed zero.
        return mul(sign|q,exp?exp+0x3f003f00u:0);
    }
}
template<int Kind>__device__ __forceinline__ uint4 decode(U v,U s0,U s1){
    return make_uint4(lift<Kind>(v<<12,s0),lift<Kind>(v<<4,s1),lift<Kind>(v<<8,s0),lift<Kind>(v,s1));
}
__device__ __forceinline__ U scale(U code){
    const U full=code?112u+code:0u;
    return full*0x00800080u;
}
__device__ __forceinline__ float4 plus(float4 a,float4 b){
    return make_float4(__fadd_rn(a.x,b.x),__fadd_rn(a.y,b.y),__fadd_rn(a.z,b.z),__fadd_rn(a.w,b.w));
}
template<int T,int Unroll,int Width>
__device__ __forceinline__ void gemm(const U* __restrict__ x,const uint4* __restrict__ w,
     const U* __restrict__ meta,float* __restrict__ out,const int*__restrict__ order,
     int m,int group,int side,int sub,int start,int stop,int part,int count,float4*tmp){
    int lane=threadIdx.x&31,warp=(threadIdx.x/32)&1;
    int split=threadIdx.x/64;
    const int g=lane/4,j=lane&3;int row=order[g];
    const bool active=unsigned(row)<unsigned(m*6);
    const int rt=active?row/6:0;
    const U* a=x+2560*rt+j;
    const int col=sub*2+side;
    const int physical=col==9?4:col;
    // Padding is already packed in the native gate-tail tile.
    float4 acc[4]={};
    #pragma unroll Unroll
    for(int i=start;i<stop;i++){
        int k=i*2+warp;
        uint4 b0=w[(k*2)*320+physical*32+lane],b1=w[(k*2+1)*320+physical*32+lane];
        if(col==9){b0=make_uint4(b0.z,b0.w,0,0);b1=make_uint4(b1.z,b1.w,0,0);}
        uint2 x0=make_uint2(a[k*16],a[k*16+4]);
        uint2 x1=make_uint2(a[k*16+8],a[k*16+12]);
        U packed=meta[k*80+col*8+g];
        #pragma unroll
        for(int r=0;r<4;r++){
            int sh=(r&1)*8+(r>>1)*4;
            U lo=scale((packed>>sh)&15u),hi=scale((packed>>(sh+16))&15u);
            U wa=reinterpret_cast<U*>(&b0)[r],wb=reinterpret_cast<U*>(&b1)[r];
            acc[r]=mma(decode<T>(wa,lo,hi),x0,acc[r]);
            acc[r]=mma(decode<T>(wb,lo,hi),x1,acc[r]);
        }
    }
    if(warp){
        #pragma unroll
        for(int r=0;r<4;r++)tmp[(split*4+r)*32+lane]=acc[r];
    }
    __syncthreads();
    if(!warp){
        int tok0=order[j*2],tok1=order[j*2+1];
        U z0=unsigned(tok0)*5+sub,z1=unsigned(tok1)*5+sub;
        if(!side&&!g&&!part){
            if(unsigned(tok0)<unsigned(m*6))out[400000+z0]=float(count);
            if(unsigned(tok1)<unsigned(m*6))out[400000+z1]=float(count);
        }
        #pragma unroll
        for(int r=0;r<4;r++){
            float4 value=plus(acc[r],tmp[(split*4+r)*32+lane]);
            int c=g+16*r+64*side;
            if(unsigned(tok0)<unsigned(m*6)){
                float*dst=out+((z0*13+part)*128+c);
                dst[0]=value.x;dst[8]=value.z;
            }
            if(unsigned(tok1)<unsigned(m*6)){
                float*dst=out+((z1*13+part)*128+c);
                dst[0]=value.y;dst[8]=value.w;
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ int visits(int tile,int gap){
   return (tile*80+79)/gap-(tile*80)/gap+1;
}
template<int Mode,int R>
__device__ __forceinline__ void epilogue(float*raw,const float*p,BF*up,BF*y,
       const int*order,unsigned*counter,int m,int eid,int sub,int gap){
   __shared__ int claim[2];
   int lane=threadIdx.x;
   // Each group includes 64 gate and 64 up channels. W1 columns are split
   // into 128-channel tiles. Exactly two tiles contribute to each group.
   constexpr int pointers=Mode==1?2:1;
   if(lane<pointers){
       int a=2*sub+lane;int group=a<5?a:a-5;
       int index=eid*5+group;
       int expected=visits(eid*5+group/2,gap)+visits(eid*5+(group+5)/2,gap);
       if constexpr(Mode==2){
           index=eid;expected=0;
           #pragma unroll
           for(int j=0;j<5;j++)expected+=visits(eid*5+j,gap);
           group=0;
       }
       cuda::atomic_ref<unsigned,cuda::thread_scope_device> ready(counter[index]);
       unsigned arrived=ready.fetch_add(1u,cuda::memory_order_acq_rel)+1u;
       if(arrived>unsigned(expected))atomicExch(counter+255,1u);
       if(arrived==unsigned(expected)){
           ready.store(0,cuda::memory_order_release);claim[lane]=group;
       }else claim[lane]=-1;
   }
   __syncthreads();
   #pragma unroll 1
   for(int c=0;c<pointers;c++){
      int grp=claim[c];
      if(grp<0)continue;
      const int span=Mode==1?2:10;
      for(int q=lane>>5;q<8*span;q+=4){
          int row=order[q/span];
          if(unsigned(row)>=unsigned(6*m))continue;
          fold158::fold<R>(raw,p,up,y,row,2*grp+q%span);
      }
   }
   __syncthreads();
}

template<int T,int Unroll,int Width,int Order,int Mode,int R>
__global__ __launch_bounds__(64*Width,1) void direct158(const U* __restrict__ x,const uint4* __restrict__ w,
        const U* __restrict__ meta,float* __restrict__ out,const int* __restrict__ rows,
        const int* __restrict__ expert,const int*__restrict__ used,int m,const float*prob,BF*up,BF*y,unsigned*counts){
    const int n=*used/8;
    if(n<6||n>6*m)return;
    int stripe=blockIdx.x;
    int half=threadIdx.x>>6;
    if constexpr(Width==1){
        if constexpr(Order==0){half=stripe&1;stripe/=2;}
        else {half=stripe/384;stripe%=384;}
    }
    const int gap=(n*400+383)/384;
    const int begin=stripe*gap,end=min((stripe+1)*gap,400*n);
    __shared__ float4 accum[128*Width];
    // Each stripe intersects at most two 80-chunk logical tiles.
    for(int loc=begin;loc<end;){
        int tile=loc/80,base=tile*80;
        const int hi=min(end,base+80),eid=tile/5;
        int first=base/gap,last=(base+79)/gap;
        int count=last-first+1,sub=tile%5,idx=last-stripe;
        const int e=expert[eid];
        if(unsigned(e)>=384u||unsigned(idx)>=13u||count>13)return;
        gemm<T,Unroll,Width>(x,w+102400*e,meta+12800*e,out,rows+eid*8,m,eid,half,sub,
                                loc-base,hi-base,idx,count,accum);
        epilogue<Mode,R>(out,prob,up,y,rows+eid*8,counts,m,eid,sub,gap);
        loc=hi;
    }
}

}
extern "C" int operate158(const unsigned*x,const uint4*w,const unsigned*meta,float*tmp,const int*rows,
       const int*expert,const int*used,const float*prob,__nv_bfloat16*up,__nv_bfloat16*y,unsigned*counter,
       int m,int implementation,int factor,int warps,cudaStream_t st){
   if(!x||!w||!meta||!tmp||!rows||!expert||!used||!prob||!y||!counter||m<4||m>8||
      uintptr_t(w)%16||uintptr_t(tmp)%4||uintptr_t(y)%2||uintptr_t(prob)%4||
      (factor!=1&&factor!=13)||warps<1||warps>8)return -6;
   if(implementation==0){
      int blocks=(60*m+warps-1)/warps;
      if(factor==13)fold158::finish<13><<<blocks,warps*32,0,st>>>(tmp,prob,up,y,m*6);
      else fold158::finish<1><<<blocks,warps*32,0,st>>>(tmp,prob,up,y,m*6);
      return int(cudaPeekAtLastError());
   }
   #define GO(M,N) if(implementation==M&&factor==N){ \
       up158::direct158<1,2,2,0,M,N><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m,prob,up,y,counter);\
       return int(cudaPeekAtLastError());}
   GO(1,1) GO(1,13) GO(2,1) GO(2,13)
   #undef GO
   return -8;
}
