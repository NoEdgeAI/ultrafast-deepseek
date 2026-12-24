// Experimental register path for the short MXFP4 gate/up projection.
// One logical task handles 64 output channels and all valid tokens for
// one routed expert. Each pair of warps mirrors the incumbent K partition.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
namespace lane537 {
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

__device__ __constant__ unsigned recipes[49]={0,0,0,0,0,0,149797,131072,116509,104858,95326,87382,80660,74899,69906,65536,61681,58255,55189,52429,49933,47663,45591,43691,41944,38837,37450,36158,34953,33826,32768,31776,30841,29960,29128,28340,27595,26887,26215,25576,24967,24386,23832,23302,22796,22311,21846,21400,20972};
template<int Kind,int Count>
__device__ __forceinline__ void lane(const U* __restrict__ x,const uint4* __restrict__ w,
    const U* __restrict__ meta,float* __restrict__ out,const int* __restrict__ order,
    int m,int side,int sub,int start,int stop,int part,int count,int piece){
    constexpr int N=Kind==0?4:2;
    int l=threadIdx.x&31,g=l/4,j=l&3;
    int row=order[g];int rt=(unsigned(row)<unsigned(m*6))?row/6:0;
    const U*a=x+2560*rt+j;
    const int col=sub*2+side,physical=col==9?4:col;
    float4 acc[2][N]={};
    #pragma unroll Count
    for(int i=start;i<stop;i++){
        #pragma unroll
        for(int parity=0;parity<2;parity++){
            int k=i*2+parity;
            int index=(k*2)*320+physical*32+l;
            U wa[N],wb[N];
            if constexpr(Kind==0){
                uint4 v=w[index],d=w[index+320];
                if(col==9){v=make_uint4(v.z,v.w,0,0);d=make_uint4(d.z,d.w,0,0);}
                #pragma unroll
                for(int r=0;r<N;r++){
                    wa[r]=reinterpret_cast<U*>(&v)[r];
                    wb[r]=reinterpret_cast<U*>(&d)[r];
                }
            }else{
                int slot=col==9?1:piece;
                uint2 v,d;
                if constexpr(Kind==1){
                    const uint2*ptr=reinterpret_cast<const uint2*>(w)+index*2+slot;
                    v=ptr[0];d=ptr[640];
                }else{
                    uint4 p=w[index],q=w[index+320];
                    v=slot?make_uint2(p.z,p.w):make_uint2(p.x,p.y);
                    d=slot?make_uint2(q.z,q.w):make_uint2(q.x,q.y);
                }
                if(col==9&&piece){v=make_uint2(0,0);d=make_uint2(0,0);}
                wa[0]=v.x;wa[1]=v.y;wb[0]=d.x;wb[1]=d.y;
            }
            uint2 x0=make_uint2(a[k*16],a[k*16+4]);
            uint2 x1=make_uint2(a[k*16+8],a[k*16+12]);
            U packed=meta[k*80+col*8+g];
            #pragma unroll
            for(int r=0;r<N;r++){
                int rc=piece*N+r;
                int sh=(rc&1)*8+(rc>>1)*4;
                U lo=scale((packed>>sh)&15u),hi=scale((packed>>(sh+16))&15u);
                acc[parity][r]=mma(decode<1>(wa[r],lo,hi),x0,acc[parity][r]);
                acc[parity][r]=mma(decode<1>(wb[r],lo,hi),x1,acc[parity][r]);
            }
        }
    }
    int tok0=order[j*2],tok1=order[j*2+1];
    U z0=unsigned(tok0)*5+sub,z1=unsigned(tok1)*5+sub;
    if(!side&&!piece&&!g&&!part){
        if(unsigned(tok0)<unsigned(m*6))out[400000+z0]=float(count);
        if(unsigned(tok1)<unsigned(m*6))out[400000+z1]=float(count);
    }
    #pragma unroll
    for(int r=0;r<N;r++){
        float4 value=plus(acc[0][r],acc[1][r]);
        int c=g+16*(piece*N+r)+64*side;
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
template<int Kind,int Count,int Warps,int Cost>
__global__ void launch(const U* __restrict__ x,const uint4* __restrict__ w,const U* __restrict__ meta,
    float* __restrict__ out,const int* __restrict__ order,const int* __restrict__ expert,const int* __restrict__ used,int m){
    const int n=*used/8;
    if(n<6||n>6*m)return;
    constexpr int halves=Kind==0?1:2;
    const int job=blockIdx.x*Warps+threadIdx.x/32;
    int stripe=job/(halves*2),side=(job/halves)&1,piece=job%halves;
    int gap=n+1+(n>24);
    int end=min((stripe+1)*gap,n*400);
    for(int loc=stripe*gap;loc<end;){
        int tile=loc/80,base=tile*80;
        int hi=min(end,base+80),eid=tile/5;
        int first,last;
        if constexpr(Cost==1){
            U mul=recipes[n];
            first=(U(base)*mul)>>20;
            last=(U(base+79)*mul)>>20;
        }else{
            first=base/gap;last=(base+79)/gap;
        }
        int count=last-first+1,sub=tile%5,idx=last-stripe;
        int e=expert[eid];
        if(unsigned(e)>=384u||unsigned(idx)>=13u||count>13)return;
        lane<Kind,Count>(x,w+102400*e,meta+12800*e,out,order+eid*8,m,side,sub,loc-base,hi-base,idx,count,piece);
        loc=hi;
    }
}
}
extern "C" __attribute__((visibility("default"))) int up537(const unsigned*x,const uint4*w,const unsigned*meta,float*tmp,const int*rows,
       const int*expert,const int*used,int m,int type,int unroll,int style,cudaStream_t st){
    if(!x||!w||!meta||!tmp||!rows||!expert||!used||m<4||m>8||uintptr_t(w)%16||uintptr_t(meta)%4||
        uintptr_t(x)%4||uintptr_t(tmp)%4||type<0||type>23||style!=2||unroll!=2||((uintptr_t(rows)|uintptr_t(expert)|uintptr_t(used))&3u))return -9;
    if(type==0){lane537::launch<0,1,1,0><<<768,32,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==1){lane537::launch<0,1,1,1><<<768,32,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==2){lane537::launch<0,1,2,0><<<384,64,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==3){lane537::launch<0,1,2,1><<<384,64,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==4){lane537::launch<0,2,1,0><<<768,32,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==5){lane537::launch<0,2,1,1><<<768,32,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==6){lane537::launch<0,2,2,0><<<384,64,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==7){lane537::launch<0,2,2,1><<<384,64,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==8){lane537::launch<1,1,1,0><<<1536,32,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==9){lane537::launch<1,1,1,1><<<1536,32,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==10){lane537::launch<1,1,2,0><<<768,64,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==11){lane537::launch<1,1,2,1><<<768,64,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==12){lane537::launch<1,2,1,0><<<1536,32,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==13){lane537::launch<1,2,1,1><<<1536,32,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==14){lane537::launch<1,2,2,0><<<768,64,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==15){lane537::launch<1,2,2,1><<<768,64,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==16){lane537::launch<2,1,1,0><<<1536,32,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==17){lane537::launch<2,1,1,1><<<1536,32,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==18){lane537::launch<2,1,2,0><<<768,64,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==19){lane537::launch<2,1,2,1><<<768,64,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==20){lane537::launch<2,2,1,0><<<1536,32,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==21){lane537::launch<2,2,1,1><<<1536,32,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==22){lane537::launch<2,2,2,0><<<768,64,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    if(type==23){lane537::launch<2,2,2,1><<<768,64,0,st>>>(x,w,meta,tmp,rows,expert,used,m);return int(cudaPeekAtLastError());}
    return -39;
}
