// Preserve all eight K-part inner chains, intermediate BF16 rounding and
// final ordered FP32 sums. No workspace, global counters or inter-CTA waits.
#include <stdint.h>
#include "../../mat/engine.cuh"
namespace merge499 {
using U=unsigned;
using Duo=__nv_bfloat162;
struct Pair{Duo lo,hi;};
template<int Layout,int Way,int Loop>
__global__ __launch_bounds__(256,1)
void layer(const U* __restrict__ x,const uint2* __restrict__ w,
           const unsigned char* __restrict__ s,BF* __restrict__ out,int m){
    constexpr bool trans=Layout!=0;
    const int rank=threadIdx.x/32,lane=threadIdx.x&31,g=lane>>2,f=lane&3;
    const int tile=trans?(Layout==1?blockIdx.x>>1:blockIdx.x&63):blockIdx.x;
    const int part=Layout==1?blockIdx.x&1:blockIdx.x>>6;
    const int offset=rank*32;
    const U*a=x+(g<m?g:0)*2048+f+offset*8;
    auto weights=w+(tile*256+offset)*32+lane;
    auto scales=s+(tile>>1)*128+offset/2;
    float4 v={};
    #pragma unroll Loop
    for(int i=0;i<16;i++){
        uint2 r0=weights[i*64],r1=weights[i*64+32];
        U k=U(112u+scales[i])*0x00800080u;
        uint2 q0=make_uint2(a[i*16],a[i*16+4]),q1=make_uint2(a[i*16+8],a[i*16+12]);
        if constexpr(trans){
            int b=part*16;
            uint2 t0=make_uint2(restored(r0.x>>b,k),restored(r0.y>>b,k));
            uint2 t1=make_uint2(restored(r1.x>>b,k),restored(r1.y>>b,k));
            v=product(make_uint4(q0.x,q0.x,q0.y,q0.y),t0,v);
            v=product(make_uint4(q1.x,q1.x,q1.y,q1.y),t1,v);
        }else{
            v=product(restore4(r0,k),q0,v);
            v=product(restore4(r1,k),q1,v);
        }
    }
    __shared__ Duo lo[8][32];
    __shared__ Duo hi[trans?1:8][32];
    lo[rank][lane]=__floats2bfloat162_rn(v.x,v.y);
    if constexpr(!trans)hi[rank][lane]=__floats2bfloat162_rn(v.z,v.w);
    __syncthreads();
    if constexpr(Way==0){
        if(rank)return;
        float4 u={};
        #pragma unroll
        for(int j=0;j<8;j++){
            float2 z=__bfloat1622float2(lo[j][lane]);
            u.x=__fadd_rn(u.x,z.x);u.y=__fadd_rn(u.y,z.y);
            if constexpr(!trans){
                z=__bfloat1622float2(hi[j][lane]);
                u.z=__fadd_rn(u.z,z.x);u.w=__fadd_rn(u.w,z.y);
            }
        }
        if constexpr(trans){
            if(g<m) *reinterpret_cast<Duo*>(out+g*1024+tile*16+part*8+f*2)=__floats2bfloat162_rn(u.x,u.y);
        }else{
            int col=tile*16+g;
            if(2*f<m){
                out[(2*f)*1024+col]=__float2bfloat16_rn(u.x);
                out[(2*f)*1024+col+8]=__float2bfloat16_rn(u.z);
            }
            if(2*f+1<m){
                out[(2*f+1)*1024+col]=__float2bfloat16_rn(u.y);
                out[(2*f+1)*1024+col+8]=__float2bfloat16_rn(u.w);
            }
        }
    }else{
        if(rank>=(trans?1:2))return;
        float2 sum={};
        #pragma unroll
        for(int j=0;j<8;j++){
            float2 v0;
            if constexpr(trans)v0=__bfloat1622float2(lo[j][lane]);
            else v0=__bfloat1622float2(rank?hi[j][lane]:lo[j][lane]);
            sum.x=__fadd_rn(sum.x,v0.x);
            sum.y=__fadd_rn(sum.y,v0.y);
        }
        if constexpr(trans){
            if(g<m)*reinterpret_cast<Duo*>(out+g*1024+tile*16+part*8+f*2)=__floats2bfloat162_rn(sum.x,sum.y);
        }else{
            int col=tile*16+rank*8+g;
            if(2*f<m)out[2*f*1024+col]=__float2bfloat16_rn(sum.x);
            if(2*f+1<m)out[(2*f+1)*1024+col]=__float2bfloat16_rn(sum.y);
        }
    }
}
}
extern "C" int merge499_run(const unsigned*x,const uint2*w,const unsigned char*scales,
                             BF*out,int m,int op,cudaStream_t stream){
    if (!x||!w||!scales||!out||m<2||m>8||((uintptr_t(x)|uintptr_t(w)|uintptr_t(scales)|uintptr_t(out))&15))return -1;
    #define TRY499(J,L,P,U) case J:merge499::layer<L,P,U><<<(L==0?64:128),256,0,stream>>>(x,w,scales,out,m);break
    #define SET499(J,L,P) TRY499(J,L,P,4);TRY499(J+1,L,P,8);TRY499(J+2,L,P,16)
    switch(op){
        SET499(0,0,0);SET499(3,0,1);SET499(6,1,0);SET499(9,2,0);
        default:return -2;
    }
    return int(cudaPeekAtLastError());
}
