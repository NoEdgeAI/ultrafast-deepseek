// Experimental register path for the short MXFP4 gate/up projection.
// One logical task handles 64 output channels and all valid tokens for
// one routed expert. Each pair of warps mirrors the incumbent K partition.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
namespace path353 {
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
// Per-SM pipelining of the exact sum. Weight fragments from iteration j+1
// are issued before consuming j. The existing split boundaries are retained.
template<int Kind>
__device__ __forceinline__ uint4 weight353(const uint4* p) {
    uint4 v;
    if constexpr(Kind==0) return *p;
    if constexpr(Kind==1)
        asm("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" :
            "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));
    if constexpr(Kind==2)
        asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" :
            "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));
    return v;
}
struct Inputs353 {
    uint4 lo,hi;
    unsigned packed;
    uint2 head,tail;
};
template<int Kind>
__device__ __forceinline__ Inputs353 take353(const uint4* w,const U* meta,const U* a,
                                             int k, int physical, int col, int lane) {
    Inputs353 s;
    s.lo=weight353<Kind>(w+(k*2)*320+physical*32+lane);
    s.hi=weight353<Kind>(w+(k*2+1)*320+physical*32+lane);
    s.packed=meta[k*80+col*8+(lane>>2)];
    s.head=make_uint2(a[k*16],a[k*16+4]);
    s.tail=make_uint2(a[k*16+8],a[k*16+12]);
    return s;
}
template<bool Transpose>
__device__ __forceinline__ void accumulate353(float4 (&acc)[4],Inputs353 v,int col) {
    if(col==9) {
        v.lo=make_uint4(v.lo.z,v.lo.w,0,0);
        v.hi=make_uint4(v.hi.z,v.hi.w,0,0);
    }
    uint4 a[4],b[4];
    #pragma unroll
    for(int r=0;r<4;r++){
        int shift=(r&1)*8+(r/2)*4;
        U low=scale((v.packed>>shift)&15u),high=scale((v.packed>>(shift+16))&15u);
        a[r]=decode<1>(reinterpret_cast<U*>(&v.lo)[r],low,high);
        b[r]=decode<1>(reinterpret_cast<U*>(&v.hi)[r],low,high);
        if constexpr(!Transpose) {
            acc[r]=mma(a[r],v.head,acc[r]);
            acc[r]=mma(b[r],v.tail,acc[r]);
        }
    }
    if constexpr(Transpose){
        #pragma unroll
        for(int r=0;r<4;r++) acc[r]=mma(a[r],v.head,acc[r]);
        #pragma unroll
        for(int r=0;r<4;r++) acc[r]=mma(b[r],v.tail,acc[r]);
    }
}
template<int Kind,int Pipeline,int Style>
__device__ __forceinline__ void body353(const U* a, const uint4* w,const U* meta,
                                         float4 (&acc)[4],int col,int start,int stop) {
    const int lane=threadIdx.x&31,warp=(threadIdx.x>>5)&1;
    int physical=col==9?4:col;
    if constexpr(Pipeline==0) {
        #pragma unroll 2
        for(int i=start;i<stop;i++){
            auto v=take353<Kind>(w,meta,a,i*2+warp,physical,col,lane);
            accumulate353<(Style&1)>(acc,v,col);
        }
    }else if constexpr(Pipeline==1){
        Inputs353 current=take353<Kind>(w,meta,a,start*2+warp,physical,col,lane);
        #pragma unroll 2
        for(int i=start+1;i<stop;i++){
            auto next=take353<Kind>(w,meta,a,i*2+warp,physical,col,lane);
            accumulate353<(Style&1)>(acc,current,col);
            current=next;
        }
        accumulate353<(Style&1)>(acc,current,col);
    } else {
        int i=start;
        #pragma unroll 1
        for(;i+2<stop;i+=3){
            auto x0=take353<Kind>(w,meta,a,i*2+warp,physical,col,lane);
            auto x1=take353<Kind>(w,meta,a,i*2+2+warp,physical,col,lane);
            auto x2=take353<Kind>(w,meta,a,i*2+4+warp,physical,col,lane);
            accumulate353<(Style&1)>(acc,x0,col);
            accumulate353<(Style&1)>(acc,x1,col);
            accumulate353<(Style&1)>(acc,x2,col);
        }
        #pragma unroll 1
        for(;i<stop;i++){
            auto v=take353<Kind>(w,meta,a,i*2+warp,physical,col,lane);
            accumulate353<(Style&1)>(acc,v,col);
        }
    }
}

template<int T,int Unroll,int Width,int Style>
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
    float4 acc[4]={};
    body353<T,Unroll,Style>(a,w,meta,acc,col,start,stop);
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
    // A bijection over 384 stripes. Use the original logical stripe index
    // for every write and for the fixed-order reduction.
    if constexpr(Order>=2) stripe=(stripe%128)*3+stripe/128;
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
        gemm<T,Unroll,Width,Order>(x,w+102400*e,meta+12800*e,out,rows+eid*8,m,eid,half,sub,
                                loc-base,hi-base,idx,count,accum);
        loc=hi;
    }
}
}

extern "C" int up353(const unsigned*x,const uint4*w,const unsigned*meta,float*tmp,const int*rows,
       const int*expert,const int*used,int m,int type,int pipeline,int style,cudaStream_t st) {
    if(!x||!w||!meta||!tmp||!rows||!expert||!used||m<4||m>8||uintptr_t(w)%16||uintptr_t(meta)%4||
       uintptr_t(x)%4||uintptr_t(tmp)%4||type<0||type>2||pipeline<0||pipeline>2||style<0||style>3)return -1;
    switch(type*12+pipeline*4+style){
        case 0: path353::direct<0,0,2,0><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 1: path353::direct<0,0,2,1><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 2: path353::direct<0,0,2,2><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 3: path353::direct<0,0,2,3><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 4: path353::direct<0,1,2,0><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 5: path353::direct<0,1,2,1><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 6: path353::direct<0,1,2,2><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 7: path353::direct<0,1,2,3><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 8: path353::direct<0,2,2,0><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 9: path353::direct<0,2,2,1><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 10: path353::direct<0,2,2,2><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 11: path353::direct<0,2,2,3><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 12: path353::direct<1,0,2,0><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 13: path353::direct<1,0,2,1><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 14: path353::direct<1,0,2,2><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 15: path353::direct<1,0,2,3><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 16: path353::direct<1,1,2,0><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 17: path353::direct<1,1,2,1><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 18: path353::direct<1,1,2,2><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 19: path353::direct<1,1,2,3><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 20: path353::direct<1,2,2,0><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 21: path353::direct<1,2,2,1><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 22: path353::direct<1,2,2,2><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 23: path353::direct<1,2,2,3><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 24: path353::direct<2,0,2,0><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 25: path353::direct<2,0,2,1><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 26: path353::direct<2,0,2,2><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 27: path353::direct<2,0,2,3><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 28: path353::direct<2,1,2,0><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 29: path353::direct<2,1,2,1><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 30: path353::direct<2,1,2,2><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 31: path353::direct<2,1,2,3><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 32: path353::direct<2,2,2,0><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 33: path353::direct<2,2,2,1><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 34: path353::direct<2,2,2,2><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        case 35: path353::direct<2,2,2,3><<<384,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m); break;
        default:return -2;
    }
    return cudaPeekAtLastError();
}
