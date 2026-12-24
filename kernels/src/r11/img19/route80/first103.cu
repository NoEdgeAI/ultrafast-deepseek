#include <stdint.h>
#include "../../mat/unpack.cuh"
using BF=__nv_bfloat16;
__device__ __forceinline__ float4 product(uint4 a,uint2 b,float4 v) {
    float4 z;
    asm volatile (
    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
    : "=f"(z.x),"=f"(z.y),"=f"(z.z),"=f"(z.w)
    : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y),
      "f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w));
    return z;
}
// Interleave both K halves of a lane on disk only for the new temporary view.
namespace route103 {
template<int N,int K,int PART,int UNROLL,int ORDER,bool Q,int Order>
__global__ __launch_bounds__(32)
void pieces(const unsigned * __restrict__ x,const void * __restrict__ w,
            const unsigned char* __restrict__ scale,float4* __restrict__ dst,int m){
    const int lane=threadIdx.x,g=lane>>2,t=lane&3;
    constexpr int cols=N/16, ktiles=K/16;
    const int block=blockIdx.x;
    int tile=ORDER==0?block/PART:block%cols;
    int rank=ORDER==0?block%PART:block/cols;
    constexpr int len=ktiles/PART;
    const int begin=rank*len;
    const unsigned* xbase=x+g*(K/2)+t+begin*8;
    int wp=(tile*ktiles+begin)*32+lane;
    float4 v={0.f,0.f,0.f,0.f};
    #pragma unroll UNROLL
    for(int i=0;i<len;i+=2){
        uint4 a0,a1;
        if constexpr(Q){
            auto z0=((const uint2*)w)[wp+i*32],z1=((const uint2*)w)[wp+i*32+32];
            unsigned factor=(112u+unsigned(scale[(tile/2)*(K/32)+(begin+i)/2]))*0x00800080u;
            a0=restore4(z0,factor);a1=restore4(z1,factor);
        }else{
            a0=((const uint4*)w)[wp+i*32];
            a1=((const uint4*)w)[wp+i*32+32];
        }
        // Unused rows are zero and never stored to the user tensor.
        uint2 b0=make_uint2(0,0),b1=b0;
        if(g<m){
            b0.x=xbase[i*8];b0.y=xbase[i*8+4];
            b1.x=xbase[i*8+8];b1.y=xbase[i*8+12];
        }
        v=product(a0,b0,v);v=product(a1,b1,v);
    }
    static_assert(N==384&&K==5120&&PART==16&&!Q);
    if constexpr(Order==0)dst[(tile*PART+rank)*32+lane]=v;
    else if constexpr(Order==5)dst[(rank*24+tile)*32+lane]=v;
    else{
        const int token=t*2;
        float*__restrict__ out=reinterpret_cast<float*>(dst);
        int at=0,dy=0;
        if constexpr(Order==1){at=((tile*16+rank)*8+token)*16+g;dy=16;}
        if constexpr(Order==2){at=(rank*8+token)*384+tile*16+g;dy=384;}
        if constexpr(Order==3){at=((token*24+tile)*16+rank)*16+g;dy=6144;}
        if constexpr(Order==4){at=(token*16+rank)*384+tile*16+g;dy=6144;}
        if(token<m){out[at]=v.x;out[at+8]=v.z;}
        if(token+1<m){out[at+dy]=v.y;out[at+dy+8]=v.w;}
    }
}

}
extern "C" int first103(const unsigned*x,const void*w,float4*buf,int m,int layout,int reorder,cudaStream_t st){
    if(!x||!w||!buf||m<4||m>8||uintptr_t(w)%16||uintptr_t(buf)%16||uintptr_t(x)%16||
        (reorder!=0&&reorder!=1))return -1;
#define APPLY(X) case X: if(reorder){route103::pieces<384,5120,16,16,1,false,X><<<384,32,0,st>>>(x,w,nullptr,buf,m);} \
    else{route103::pieces<384,5120,16,16,0,false,X><<<384,32,0,st>>>(x,w,nullptr,buf,m);} break;
    switch(layout){
        APPLY(0) APPLY(1) APPLY(2) APPLY(3) APPLY(4) APPLY(5)
        default:return -2;
    }
#undef APPLY
    return cudaPeekAtLastError();
}
