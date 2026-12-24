// Experimental register path for the short MXFP4 gate/up projection.
// One logical task handles 64 output channels and all valid tokens for
// one routed expert. Each pair of warps mirrors the incumbent K partition.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
namespace pair447 {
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
template<int T,int Unroll,int Width,int Mode>
__device__ __forceinline__ void gemm(const U* __restrict__ x,const uint4* __restrict__ w,
     const U* __restrict__ meta,float* __restrict__ out,const int*__restrict__ order,
     int m,int group,int side,int sub,int start,int stop,int part,int count,float4*tmp,int halfpair){
    int lane=threadIdx.x&31,warp=(threadIdx.x/32)&1;
    int split=threadIdx.x/64;
    const int g=lane/4,j=lane&3;int row=order[g];
    const bool active=unsigned(row)<unsigned(m*6);
    const int rt=active?row/6:0;
    const U* a=x+2560*rt+j;
    const int col=sub*2+side;
    const int physical=col==9?4:col;
    // Padding is already packed in the native gate-tail tile.
    float4 acc[2]={};
    #pragma unroll Unroll
    for(int i=start;i<stop;i++){
        int k=i*2+warp;
        const uint4* base=w+(k*2)*320+physical*32+lane;
        uint2 b0,b1;
        // Physical tile 4 is shared by the short tail, as in direct105.
        if constexpr(Mode&1){
            uint4 p=base[0],q=base[320];
            const bool high=halfpair||col==9;
            b0=high?make_uint2(p.z,p.w):make_uint2(p.x,p.y);
            b1=high?make_uint2(q.z,q.w):make_uint2(q.x,q.y);
        }else{
            const uint2* addr=reinterpret_cast<const uint2*>(base)+(col==9?1:halfpair);
            b0=addr[0];b1=addr[640];
        }
        if(col==9&&halfpair){b0=make_uint2(0,0);b1=make_uint2(0,0);}
        uint2 x0=make_uint2(a[k*16],a[k*16+4]);
        uint2 x1=make_uint2(a[k*16+8],a[k*16+12]);
        U packed=meta[k*80+col*8+g];
        #pragma unroll
        for(int r=0;r<2;r++){
            int sh=r*8+halfpair*4;
            U lo=scale((packed>>sh)&15u),hi=scale((packed>>(sh+16))&15u);
            U wa=reinterpret_cast<U*>(&b0)[r],wb=reinterpret_cast<U*>(&b1)[r];
            acc[r]=mma(decode<T>(wa,lo,hi),x0,acc[r]);
            acc[r]=mma(decode<T>(wb,lo,hi),x1,acc[r]);
        }
    }
    if(warp){
        #pragma unroll
        for(int r=0;r<2;r++)tmp[(split*2+r)*32+lane]=acc[r];
    }
    __syncthreads();
    if(!warp){
        int tok0=order[j*2],tok1=order[j*2+1];
        U z0=unsigned(tok0)*5+sub,z1=unsigned(tok1)*5+sub;
        if(!side&&!halfpair&&!g&&!part){
            if(unsigned(tok0)<unsigned(m*6))out[400000+z0]=float(count);
            if(unsigned(tok1)<unsigned(m*6))out[400000+z1]=float(count);
        }
        #pragma unroll
        for(int r=0;r<2;r++){
            float4 value=plus(acc[r],tmp[(split*2+r)*32+lane]);
            int c=g+16*(r+2*halfpair)+64*side;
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
template<int T,int Unroll,int Width,int Order,int Mode>
__global__ __launch_bounds__(64*Width,1) void direct(const U* __restrict__ x,const uint4* __restrict__ w,
        const U* __restrict__ meta,float* __restrict__ out,const int* __restrict__ rows,
        const int* __restrict__ expert,const int*__restrict__ used,int m){
    const int n=*used/8;
    if(n<6||n>6*m)return;
    constexpr int Parts=4/Width;
    const int b=blockIdx.x;
    int stripe=(Order&2)?b%384:b/Parts;
    int part=(Order&2)?b/384:b%Parts;
    int id=part*Width+(threadIdx.x>>6);
    int half=(Order&1)?(id&1):(id>>1);
    int halfpair=(Order&1)?(id>>1):(id&1);
    const int gap=(n*400+383)/384;
    const int begin=stripe*gap,end=min((stripe+1)*gap,400*n);
    __shared__ float4 accum[64*Width];
    // Each stripe intersects at most two 80-chunk logical tiles.
    for(int loc=begin;loc<end;){
        int tile=loc/80,base=tile*80;
        const int hi=min(end,base+80),eid=tile/5;
        int first=base/gap,last=(base+79)/gap;
        int count=last-first+1,sub=tile%5,idx=last-stripe;
        const int e=expert[eid];
        if(unsigned(e)>=384u||unsigned(idx)>=13u||count>13)return;
        gemm<T,Unroll,Width,Mode>(x,w+102400*e,meta+12800*e,out,rows+eid*8,m,eid,half,sub,
                                loc-base,hi-base,idx,count,accum,halfpair);
        loc=hi;
    }
}
}
extern "C" int up447(const unsigned*x,const uint4*w,const unsigned*meta,float*tmp,const int*rows,
       const int*expert,const int*used,int m,int type,int unroll,int style,cudaStream_t st){
    if(!x||!w||!meta||!tmp||!rows||!expert||!used||m<4||m>8||uintptr_t(w)%16||uintptr_t(meta)%4||
        uintptr_t(x)%4||uintptr_t(tmp)%4||type<0||type>15||style!=2||unroll!=2)return -9;
    if(type==0){pair447::direct<1,2,4,0,0><<<384,256,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==1){pair447::direct<1,2,4,0,1><<<384,256,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==2){pair447::direct<1,2,4,1,0><<<384,256,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==3){pair447::direct<1,2,4,1,1><<<384,256,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==4){pair447::direct<1,2,2,0,0><<<768,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==5){pair447::direct<1,2,2,0,1><<<768,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==6){pair447::direct<1,2,2,1,0><<<768,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==7){pair447::direct<1,2,2,1,1><<<768,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==8){pair447::direct<1,2,2,2,0><<<768,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==9){pair447::direct<1,2,2,2,1><<<768,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==10){pair447::direct<1,2,1,0,0><<<1536,64,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==11){pair447::direct<1,2,1,0,1><<<1536,64,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==12){pair447::direct<1,1,4,0,0><<<384,256,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==13){pair447::direct<1,4,4,0,0><<<384,256,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==14){pair447::direct<1,1,2,0,0><<<768,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==15){pair447::direct<1,4,2,0,0><<<768,128,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    return -10;
}
