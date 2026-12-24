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

// Construct the normal interval. The reference CUDA exp2f can differ
// at exponent -127, so always keep that routine outside normal range.
__device__ __forceinline__ float e8pow(int a,int b) {
    int e=a+b-127;
    unsigned normal=(unsigned)e<<23;
    if((unsigned)(e-1)<254u)return __uint_as_float(normal);
    return scale32(a,b);
}
template<int Mode>
__device__ __forceinline__ float scaleop(int a,int b) {
    if constexpr(Mode&1) return e8pow(a,b);
    return scale32(a,b);
}
template<int SPLITS,int KB,bool INLINEQ,bool PARALLEL,int Mode>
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
                if constexpr(Mode&2) {
                    unsigned p=__vmaxu2(b[0].x&0x7fff7fffu,b[0].y&0x7fff7fffu);
                    unsigned q=__vmaxu2(b[1].x&0x7fff7fffu,b[1].y&0x7fff7fffu);
                    unsigned both=__vmaxu2(p,q);
                    maxmag=max(both&0x7fffu,both>>16);
                } else {
                    #pragma unroll
                    for(int j=0;j<8;j++)maxmag=max(maxmag,unsigned(reinterpret_cast<unsigned short*>(b)[j])&0x7fffu);
                }
                maxmag=max(maxmag,__shfl_xor_sync(0xffffffffu,maxmag,1));
                maxmag=max(maxmag,__shfl_xor_sync(0xffffffffu,maxmag,2));
                // For BF16, ceil(log2(amax/448)) is a comparison at 1.75.
                // ceil(log2(1e-4/448)) == -22.
                int se=max(105,int(maxmag>>7)-8+int((maxmag&127)>96));
                b2=__shfl_sync(0xffffffffu,se,tid*8);
                b3=__shfl_sync(0xffffffffu,se,tid*8+4);
                float inverse=__int_as_float((254-se)<<23);
                unsigned short v[4];
                #pragma unroll
                for(int j=0;j<4;j++){
                    float2 pair=__bfloat1622float2(reinterpret_cast<__nv_bfloat162*>(b)[j]);
                    pair.x*=inverse;pair.y*=inverse;
                    v[j]=__nv_cvt_float2_to_fp8x2(pair,__NV_SATFINITE,__NV_E4M3);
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
            acc.x+=dot.x*scaleop<Mode>(a0,b2);
            acc.y+=dot.y*scaleop<Mode>(a0,b3);
            acc.z+=dot.z*scaleop<Mode>(a1,b2);
            acc.w+=dot.w*scaleop<Mode>(a1,b3);
        }
    }
    __shared__ float tmp[SPLITS][128];
    if(PARALLEL){
        tmp[warp][lane]=acc.x;tmp[warp][lane+32]=acc.y;
        tmp[warp][lane+64]=acc.z;tmp[warp][lane+96]=acc.w;
        __syncthreads();
        if(t<128){
            int r=(Mode&4)?t/16:col+((t>>5)&1);
            int off=tile*16+((Mode&4)?(t%16):group+(t>>6)*8);
            int slot=(Mode&4)?((t%8)*4+(r>>1)+(r&1)*32+(t&8)*8):t;
            float sum=0.f;
            #pragma unroll
            for(int i=0;i<SPLITS;i++)sum+=tmp[i][slot];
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

#define FORWARD(S,K,IN,FLAGS) mx89<S,K/32,IN,true,FLAGS><<<n/16,32*S,0,stream>>>(x,xs,(uint4*)w,(uint16_t*)ws,(__nv_bfloat16*)out,m,n)
#define CASE(S,K,F) case F: if(xs) {FORWARD(S,K,false,F);}else{FORWARD(S,K,true,F);}break;
#define SHAPE(S,K) if(k==K&&split==S){switch(para){ CASE(S,K,1);CASE(S,K,2);CASE(S,K,3);CASE(S,K,4);CASE(S,K,5);CASE(S,K,7);default:return -3;}}
extern "C" int mx9(const uint8_t* x,const uint8_t* xs,const uint8_t* w,const uint8_t* ws,void* out,int m,int n,int k,int split,int para,cudaStream_t stream){
    if(n%16||k%32||m<1||m>8)return -1;
    SHAPE(16,5120)else SHAPE(8,1280)else SHAPE(8,1024)else SHAPE(4,288)else return -2;
    return int(cudaPeekAtLastError());
}
__global__ void scales_all(unsigned* o) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float x=scale32(i>>8,i&255);
    float y=e8pow(i>>8,i&255);
    o[i]=__float_as_uint(x)!=__float_as_uint(y);
}
extern "C" int scale_check(unsigned* o,cudaStream_t stream){
    scales_all<<<256,256,0,stream>>>(o);return int(cudaPeekAtLastError());
}
