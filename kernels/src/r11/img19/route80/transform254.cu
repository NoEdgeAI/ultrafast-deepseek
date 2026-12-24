// Experimental register path for the short MXFP4 gate/up projection.
// One logical task handles 64 output channels and all valid tokens for
// one routed expert. Each pair of warps mirrors the incumbent K partition.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
namespace transform254 {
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


template<int B>__device__ __forceinline__ U rot(U v){
    return __funnelshift_l(v,v,B);
}
template<int M>__device__ __forceinline__ uint4 expand254(U w,U a,U b){
    constexpr U bits=0x81c081c0u;
    if constexpr((M&3)==0){
        auto one=[](U v){return ((v&0x70007000u)>>6)|(v&0x80008000u);};
        return make_uint4(mul(one(w<<12),a),mul(one(w<<4),b),
                          mul(one(w<<8),a),mul(one(w),b));
    }else if constexpr((M&3)==1){
        U next=rot<26>(w);
        U bot=(next&0xdc01dc01u)|(w&0x00880088u);
        U top=(next&0x01dc01dcu)|(w&0x88008800u);
        return make_uint4(mul(rot<12>(bot)&bits,a),mul((top<<4)&bits,b),
                          mul(rot<8>(bot)&bits,a),mul(top&bits,b));
    }else if constexpr((M&3)==2){
        // Unpack two nibbles into two adjacent exponent-byte groups.
        U lo=((w<<6)&0x1dc01dc0u)|(rot<12>(w)&0x80088008u);
        U hi=((w>>2)&0x1dc01dc0u)|(rot<4>(w)&0x80088008u);
        return make_uint4(mul(lo&bits,a),mul(hi&bits,b),
                          mul(rot<28>(lo)&bits,a),mul(rot<28>(hi)&bits,b));
    }else{
        U s=0x80008000u,v=0x01c001c0u;
        return make_uint4(mul(((w<<12)&s)|((w<<6)&v),a),mul(((w<<4)&s)|((w>>2)&v),b),
                          mul(((w<<8)&s)|((w<<2)&v),a),mul((w&s)|((w>>6)&v),b));
    }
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
            U c0=(packed>>sh)&15u,c1=(packed>>(sh+16))&15u;
            U lo=0x77007700u+c0*0x00800080u;
            U hi=0x77007700u+c1*0x00800080u;
            if constexpr(T<4){
                lo=c0?lo:0u;hi=c1?hi:0u;
            }else if constexpr(T<8){
                if(r>=2&&physical==4){lo=0;hi=0;}
            }else if constexpr(T<12){
                if(r>=2&&physical==4)continue;
            }else{
                if(r>=2){lo=c0?lo:0u;hi=c1?hi:0u;}
            }
            U wa=reinterpret_cast<U*>(&b0)[r],wb=reinterpret_cast<U*>(&b1)[r];
            acc[r]=mma(expand254<T>(wa,lo,hi),x0,acc[r]);
            acc[r]=mma(expand254<T>(wb,lo,hi),x1,acc[r]);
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
template<int T,int Unroll,int Width,int Order>
__global__ __launch_bounds__(64*Width,1) void direct(const U* __restrict__ x,const uint4* __restrict__ w,
        const U* __restrict__ meta,float* __restrict__ out,const int* __restrict__ rows,
        const int* __restrict__ expert,const int*__restrict__ used,int m){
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
        loc=hi;
    }
}
}

extern "C" int run254(const unsigned*x,const uint4*w,const unsigned*meta,float*tmp,const int*rows,
       const int*expert,const int*used,int m,int type,int unroll,int style,cudaStream_t st){
    if(!x||!w||!meta||!tmp||!rows||!expert||!used||m<4||m>8||uintptr_t(w)%16||uintptr_t(meta)%4||
        uintptr_t(x)%4||uintptr_t(tmp)%4||type<0||type>15||style!=2)return -9;
#define SET254(T,U) if(type==T&&unroll==U){transform254::direct<T,U,2,0><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    SET254(0,2)
    SET254(1,2)
    SET254(2,2)
    SET254(3,2)
    SET254(4,1)
    SET254(4,2)
    SET254(4,4)
    SET254(5,1)
    SET254(5,2)
    SET254(5,4)
    SET254(6,2)
    SET254(7,2)
    SET254(8,1)
    SET254(8,2)
    SET254(8,4)
    SET254(9,1)
    SET254(9,2)
    SET254(9,4)
    SET254(10,1)
    SET254(10,2)
    SET254(10,4)
    SET254(11,2)
    SET254(12,1)
    SET254(12,2)
    SET254(12,4)
    SET254(13,2)
    SET254(14,2)
    SET254(15,2)
#undef SET254
    return -10;
}
