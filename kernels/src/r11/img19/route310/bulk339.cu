// Isolated large projection experiment for the prefill path. Stick to
// one MMA per 32 input features; preserve the FP32 scale and running sum.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math_constants.h>
namespace dense339 {
using U=uint32_t;using C=uint8_t;using bf=__nv_bfloat16;
__device__ __forceinline__ float4 mma(uint4 a,U x,U y){
    float4 q;float z=0.f;
    asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
      : "=f"(q.x),"=f"(q.y),"=f"(q.z),"=f"(q.w)
      : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(x),"r"(y),"f"(z));
    return q;
}
template<int E>__device__ __forceinline__ float scale(int a,int b){
    if constexpr(E==1)return __uint_as_float(U(min(255,max(0,a+b-127)))<<23);
    if constexpr(E==2)return __uint_as_float((U(a+b-127))<<23); // Normal, bounded calibration data only.
    float z;
    float x=float(a+b-254);
    asm("ex2.approx.ftz.f32 %0,%1;":"=f"(z):"f"(x));
    return z;
}
template<int E>
__device__ __forceinline__ void dot(float4& acc,uint4 a,U l,U r,int x0,int x1,int y0,int y1){
    float4 t=mma(a,l,r);
    acc.x=__fmaf_rn(t.x,scale<E>(x0,y0),acc.x);
    acc.y=__fmaf_rn(t.y,scale<E>(x0,y1),acc.y);
    acc.z=__fmaf_rn(t.z,scale<E>(x1,y0),acc.z);
    acc.w=__fmaf_rn(t.w,scale<E>(x1,y1),acc.w);
}
__device__ __forceinline__ void out2(bf* p,float a,float b){
    *reinterpret_cast<__nv_bfloat162*>(p)=__floats2bfloat162_rn(a,b);
}
// P=0, load row-major activations directly. P=1, amortize a separate
// rearrangement of activation rows over every 16-column output group.
__global__ void layout(const U* a,const C* scale,uint4* result,uint16_t* ex,int m,int kb){
    int lane=threadIdx.x&31;
    int index=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    int r=(index/kb)*16+lane/4,k=index%kb,t=lane&3;
    if((index/kb)*16>=m)return;
    const U* z=a+r*kb*8+k*8+t;
    int j=8*kb*8;
    result[index*32+lane]=make_uint4(r<m?z[0]:0,r+8<m?z[j]:0,r<m?z[4]:0,r+8<m?z[j+4]:0);
    if(!t){
        U x=r<m?scale[r*kb+k]:127;
        U y=r+8<m?scale[(r+8)*kb+k]:127;
        ex[index*8+lane/4]=uint16_t(x|(y<<8));
    }
}
template<int M,int N,int R,int S,int P,int E,int UNROLL>
__global__ __launch_bounds__(R*S*32)
void product(const U* __restrict__ x,const C* __restrict__ xs,const uint4* __restrict__ w,const uint16_t* __restrict__ ws,
             const uint4* __restrict__ xp,const uint16_t* __restrict__ sp,bf* __restrict__ out,int m,int n,int kb){
    constexpr int mr=16*M,nc=16*N;
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    int warp=threadIdx.x>>5;
    int bx=(blockIdx.x*S+warp%S)*nc;
    int by=(blockIdx.y*R+warp/S)*mr;
    if(bx>=n||by>=m)return;
    float4 sum[M][N][2]={};
    #pragma unroll UNROLL
    for(int k=0;k<kb;k++){
        uint4 a[M],b[N];U sa[M],sb[N];
        #pragma unroll
        for(int j=0;j<N;j++){
            int id=(bx/16+j)*kb+k;
            b[j]=w[id*32+lane];
            sb[j]=reinterpret_cast<const U*>(ws+id*8)[t];
        }
        #pragma unroll
        for(int i=0;i<M;i++){
            int r=by+16*i+g;
            if constexpr(P){
                int id=(by/16+i)*kb+k;
                if(by+16*i<m){a[i]=xp[id*32+lane];sa[i]=sp[id*8+g];}
                else{a[i]=make_uint4(0,0,0,0);sa[i]=0x7f7f;}
            }else{
                const U* z=x+r*kb*8+k*8+t;
                int j=8*kb*8;
                a[i]=make_uint4(r<m?z[0]:0,r+8<m?z[j]:0,r<m?z[4]:0,r+8<m?z[j+4]:0);
                U x0=r<m?xs[r*kb+k]:127;
                U x1=r+8<m?xs[(r+8)*kb+k]:127;
                sa[i]=x0|(x1<<8);
            }
        }
        #pragma unroll
        for(int i=0;i<M;i++){
            #pragma unroll
            for(int j=0;j<N;j++){
                int a0=sa[i]&255,a1=sa[i]>>8;
                int b0=sb[j]&255,b1=(sb[j]>>16)&255,b2=(sb[j]>>8)&255,b3=sb[j]>>24;
                dot<E>(sum[i][j][0],a[i],b[j].x,b[j].z,a0,a1,b0,b1);
                dot<E>(sum[i][j][1],a[i],b[j].y,b[j].w,a0,a1,b2,b3);
            }
        }
    }
    #pragma unroll
    for(int i=0;i<M;i++){
        int row=by+i*16+g;
        #pragma unroll
        for(int j=0;j<N;j++){
            #pragma unroll
            for(int h=0;h<2;h++){
                bf* dst=out+row*n+bx+j*16+t*2+h*8;
                float4 a=sum[i][j][h];
                if(row<m)out2(dst,a.x,a.y);
                if(row+8<m)out2(dst+n*8,a.z,a.w);
            }
        }
    }
}
template<int M,int N,int R,int S,int P,int E,int U0>
int launch(const U*x,const C*xs,const uint4*w,const uint16_t*ws,bf*out,uint4*tmp,int m,int n,int kb,cudaStream_t st){
    int tiles=((m+15)/16)*kb;
    uint16_t* sp=(uint16_t*)(tmp+tiles*32);
    if constexpr(P)layout<<<(tiles+3)/4,128,0,st>>>(x,xs,tmp,sp,m,kb);
    dim3 grid((n+N*S*16-1)/(N*S*16),(m+M*R*16-1)/(M*R*16));
    product<M,N,R,S,P,E,U0><<<grid,R*S*32,0,st>>>(x,xs,w,ws,tmp,sp,out,m,n,kb);
    return (int)cudaPeekAtLastError();
}
}
extern "C" int bulk339(const void*x,const void*xs,const void*w,const void*ws,void*out,void*tmp,
                      int m,int k,int n,int mode,cudaStream_t st){
    using namespace dense339;
    if(!x||!xs||!w||!ws||!out||!tmp||m<1||m>4096||k<32||k>8192||k%32||n<64||n>25600||n%64||
      (uintptr_t(w)&15)||(uintptr_t(ws)&3)||(uintptr_t(tmp)&15)||(uintptr_t(x)&3)||(uintptr_t(out)&3))return -1;
    #define PICK(A,M,N,R,S,P,E,T) case A:return launch<M,N,R,S,P,E,T>((const U*)x,(const C*)xs,(const uint4*)w,(const uint16_t*)ws,(bf*)out,(uint4*)tmp,m,n,k/32,st)
    switch(mode){
        PICK(0,2,2,2,2,0,0,1);
        PICK(1,2,2,2,2,0,1,1);
        PICK(2,2,2,2,2,0,2,1);
        PICK(3,2,2,2,2,1,0,1);
        PICK(4,2,2,2,2,1,1,1);
        PICK(5,2,2,2,2,1,2,1);
        PICK(6,1,2,2,2,0,0,2);
        PICK(7,1,2,2,2,0,1,2);
        PICK(8,1,2,2,2,0,2,2);
        PICK(9,1,2,2,2,1,0,2);
        PICK(10,1,2,2,2,1,1,2);
        PICK(11,1,2,2,2,1,2,2);
        PICK(12,2,1,2,4,0,0,2);
        PICK(13,2,1,2,4,0,1,2);
        PICK(14,2,1,2,4,0,2,2);
        PICK(15,2,1,2,4,1,0,2);
        PICK(16,2,1,2,4,1,1,2);
        PICK(17,2,1,2,4,1,2,2);
        PICK(18,2,2,2,2,0,0,2);
        PICK(19,2,2,2,2,0,1,2);
        PICK(20,2,2,2,2,0,2,2);
        PICK(21,2,2,2,2,1,0,2);
        PICK(22,2,2,2,2,1,1,2);
        PICK(23,2,2,2,2,1,2,2);
        PICK(24,2,4,2,1,0,0,1);
        PICK(25,2,4,2,1,0,1,1);
        PICK(26,2,4,2,1,0,2,1);
        PICK(27,2,4,2,1,1,0,1);
        PICK(28,2,4,2,1,1,1,1);
        PICK(29,2,4,2,1,1,2,1);
        PICK(30,4,2,1,2,0,0,1);
        PICK(31,4,2,1,2,0,1,1);
        PICK(32,4,2,1,2,0,2,1);
        PICK(33,4,2,1,2,1,0,1);
        PICK(34,4,2,1,2,1,1,1);
        PICK(35,4,2,1,2,1,2,1);
        PICK(36,1,4,2,1,0,0,2);
        PICK(37,1,4,2,1,0,1,2);
        PICK(38,1,4,2,1,0,2,2);
        PICK(39,1,4,2,1,1,0,2);
        PICK(40,1,4,2,1,1,1,2);
        PICK(41,1,4,2,1,1,2,2);
        PICK(42,4,1,1,4,0,0,2);
        PICK(43,4,1,1,4,0,1,2);
        PICK(44,4,1,1,4,0,2,2);
        PICK(45,4,1,1,4,1,0,2);
        PICK(46,4,1,1,4,1,1,2);
        PICK(47,4,1,1,4,1,2,2);
        default:return -2;
    }
    #undef PICK
}

