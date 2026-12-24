// Native SM89 FP8. Each lane computes 2 x 2 outputs, preserving the
// reference K32 scaling, split order and final BF16 conversion.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
__device__ __forceinline__ float4 outer(uint4 a,uint32_t b0,uint32_t b1) {
    float4 d;float z=0.f;
    asm volatile(
     "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
     : "=f"(d.x),"=f"(d.y),"=f"(d.z),"=f"(d.w)
     : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1),"f"(z));
    return d;
}
__device__ __forceinline__ float scale32(int a,int b){
    return exp2f(float(a+b-254));
}

template<int TYPE>
__device__ __forceinline__ unsigned short compact_pair(unsigned bf,int se){
    unsigned offset=unsigned(se-15)*0x00800080u;
    unsigned mag=bf&0x7fff7fff;
    unsigned x;
    if constexpr(TYPE==1)x=__vsubus2(mag,offset);
    else if constexpr(TYPE==2){
        unsigned y=(mag|0x80008000u)-offset;
        unsigned flag=(y>>15)&0x00010001u;
        x=y&((flag<<15)-flag);
    }else{
        int lo=max(0,int(mag&0xffff)-int(offset&0xffff));
        int hi=max(0,int(mag>>16)-int(offset>>16));
        x=lo|(hi<<16);
    }
    unsigned half2=(x<<3)|(bf&0x80008000u);
    unsigned short bits;
    asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;":"=h"(bits):"r"(half2));
    return bits;
}
template<int MODE>
__device__ __forceinline__ float apply_scale(int a,int b){
    if constexpr(MODE&8){
        int E=a+b-127;
        if((unsigned)(E-1)<254)return __uint_as_float(unsigned(E)<<23);
    }
    return scale32(a,b);
}
template<int SPLITS,int KB,bool INLINEQ,bool PARALLEL,int MODE>
__global__ __launch_bounds__(SPLITS*32,1)
void mx89(const uint8_t* __restrict__ x,const uint8_t* __restrict__ xs,
          const uint4* __restrict__ weight,const uint16_t* __restrict__ ws,
          __nv_bfloat16* __restrict__ output,int m,int n) {
    const int t=threadIdx.x,warp=t>>5,lane=t&31;
    const int group=lane>>2,tid=lane&3;
    const int tile=blockIdx.x;
    float4 acc=make_float4(0,0,0,0);
    const int col=tid*2;
    const int row=group;
    const uint4* w=weight+tile*KB*32+lane;
    const uint16_t* s=ws+tile*KB*8+group;
    #pragma unroll
    for(int i=0;i<(KB+SPLITS-1)/SPLITS;i++){
        int k=warp+i*SPLITS;
        if(k<KB){
            uint4 a=w[k*32];int scale_a=s[k*8];
            uint32_t b0,b1;int b2,b3;
            if(INLINEQ){
                const auto* src=(const uint2*)((const __nv_bfloat16*)x+row*KB*32+k*32)+tid;
                uint2 b[2]={make_uint2(0,0),make_uint2(0,0)};
                if(row<m){b[0]=src[0];b[1]=src[4];}
                unsigned maxmag=0;
                #pragma unroll
                for(int j=0;j<8;j++)maxmag=max(maxmag,unsigned(reinterpret_cast<unsigned short*>(b)[j])&0x7fffu);

                maxmag=max(maxmag,__shfl_xor_sync(0xffffffffu,maxmag,1));
                maxmag=max(maxmag,__shfl_xor_sync(0xffffffffu,maxmag,2));
                // For BF16, ceil(log2(amax/448)) is a comparison at 1.75.
                // ceil(log2(1e-4/448)) == -22.
                int se=max(105,int(maxmag>>7)-8+int((maxmag&127)>96));
                b2=__shfl_sync(0xffffffffu,se,tid*8);
                b3=__shfl_sync(0xffffffffu,se,tid*8+4);
                unsigned short v[4];
                #pragma unroll
                for(int j=0;j<4;j++){
                    v[j]=compact_pair<MODE&3>(reinterpret_cast<unsigned*>(b)[j],se);
                }
                b0=unsigned(v[0])|(unsigned(v[1])<<16);
                b1=unsigned(v[2])|(unsigned(v[3])<<16);
            }else{
            const uint32_t* src=(const uint32_t*)(x+row*KB*32+k*32)+tid;
            b0=row<m?src[0]:0;b1=row<m?src[4]:0;
            b2=col<m?xs[col*KB+k]:127;
            b3=col+1<m?xs[(col+1)*KB+k]:127;
            }
            float4 dot=outer(a,b0,b1);
            int a0=scale_a&255, a1=scale_a>>8;
            acc.x+=dot.x*apply_scale<MODE>(a0,b2);
            acc.y+=dot.y*apply_scale<MODE>(a0,b3);
            acc.z+=dot.z*apply_scale<MODE>(a1,b2);
            acc.w+=dot.w*apply_scale<MODE>(a1,b3);
        }
    }
    __shared__ float tmp[SPLITS][128];
    if(PARALLEL){
        tmp[warp][lane]=acc.x;tmp[warp][lane+32]=acc.y;
        tmp[warp][lane+64]=acc.z;tmp[warp][lane+96]=acc.w;
        __syncthreads();
        if(t<128){
            int r=col+((t>>5)&1);
            int off=tile*16+group+(t>>6)*8;
            float sum=0.f;
            #pragma unroll
            for(int i=0;i<SPLITS;i++)sum+=tmp[i][t];
            if(r<m)output[r*n+off]=__float2bfloat16_rn(sum);
        }
    }else{
        reinterpret_cast<float4*>(tmp[warp])[lane]=acc;
        __syncthreads();
        if(warp==0){
            float4 res=make_float4(0,0,0,0);
            #pragma unroll
            for(int i=0;i<SPLITS;i++){
                float4 a=reinterpret_cast<float4*>(tmp[i])[lane];
                res.x+=a.x;res.y+=a.y;res.z+=a.z;res.w+=a.w;
            }
            int off=tile*16+group;
            if(col<m){output[col*n+off]=__float2bfloat16_rn(res.x);output[col*n+off+8]=__float2bfloat16_rn(res.z);}
            if(col+1<m){output[(col+1)*n+off]=__float2bfloat16_rn(res.y);output[(col+1)*n+off+8]=__float2bfloat16_rn(res.w);}
        }
    }
}

#define FIRE(P,K,M) case M:mx89<P,K/32,true,true,M><<<n/16,32*P,0,st>>>(x,nullptr,(const uint4*)w,(const uint16_t*)ws,(__nv_bfloat16*)out,m,n);break
#define SET(P,K) if(k==K&&split==P){switch(mode){FIRE(P,K,1);FIRE(P,K,2);FIRE(P,K,3);FIRE(P,K,9);FIRE(P,K,10);FIRE(P,K,11);default:return -22;}}
extern "C" int mx15(const uint8_t*x,const uint8_t*xs,const uint8_t*w,const uint8_t*ws,void*out,
          int m,int n,int k,int split,int mode,cudaStream_t st){
    if(!x||xs||!w||!ws||!out||m<1||m>8||n%16||n<16)return -21;
    SET(16,5120) else SET(8,1024) else SET(4,288) else return -20;
    return int(cudaPeekAtLastError());
}
__device__ __forceinline__ unsigned threshold(unsigned mag){
    return max(105,int(mag>>7)-8+int((mag&127)>96));
}
__global__ void all_scale(unsigned* bad,unsigned* active){
    unsigned t=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned val=t&65535u,se=105+(t>>16);
    if(se>247u||(val&32767u)>32639u||threshold(val&32767u)>se)return;
    unsigned y=((val*173u+911u)&0xffffu);
    if((y&32767u)>32639u||threshold(y&32767u)>se)y=0x8000u;
    unsigned pair=(y<<16)|val;
    float2 a=__bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&pair));
    float inv=__int_as_float((254-se)<<23);
    a.x*=inv;a.y*=inv;
    unsigned short gold=__nv_cvt_float2_to_fp8x2(a,__NV_SATFINITE,__NV_E4M3);
    bool mismatch=(gold!=compact_pair<1>(pair,se))|(gold!=compact_pair<2>(pair,se))|(gold!=compact_pair<3>(pair,se));
    atomicAdd(active,1);
    if(mismatch)atomicAdd(bad,1);
}
extern "C" int verify15(unsigned* d,unsigned* a,cudaStream_t st){
    all_scale<<<143*256,256,0,st>>>(d,a);
    return int(cudaPeekAtLastError());
}
