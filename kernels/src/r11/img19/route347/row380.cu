// Isolated large projection experiment for the prefill path. Stick to
// one MMA per 32 input features; preserve the FP32 scale and running sum.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math_constants.h>
namespace dense380 {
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
    int blocks=((m+15)/16)*kb;
    a+=blockIdx.z*m*kb*8;
    scale+=blockIdx.z*m*kb;
    result+=blockIdx.z*blocks*32;
    ex+=blockIdx.z*blocks*8;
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
    int blocks=((m+15)/16)*kb;
    xp+=blockIdx.z*blocks*32;
    sp+=blockIdx.z*blocks*8;
    w+=blockIdx.z*(n/16)*kb*32;
    ws+=blockIdx.z*(n/16)*kb*8;
    out+=blockIdx.z*m*n;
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
}
// Exact row-parallel WO_B. Exchange the quantized WO_A activations and
// their UE8M0 scales before the projection. Local reduction sees all shards
// in the original TP8 order and rounds each partial to BF16 first.
#include "link.h"
#include <cstdint>
namespace row380 {
using Byte = uint8_t;
using Word = unsigned long long;
using namespace dense380;
constexpr int K = 1024;
constexpr int N = 5120;
constexpr int Ranks = 8;

__device__ __forceinline__ Word read_cell(Cell* c) {
    Word x;
    asm volatile("ld.acquire.sys.global.u64 %0,[%1];":"=l"(x):"l"(c):"memory");
    return x;
}

__device__ __forceinline__ void publish(Cell* c, Word x) {
    asm volatile("st.release.sys.global.u64 [%0],%1;"::"l"(c),"l"(x):"memory");
}

template<int Phase>
__global__ void barrier(Flags* f, unsigned* seq, int rank) {
    int i = threadIdx.x;
    unsigned g = *seq+1;
    if (i == 0) publish(f->fence[Phase]+rank,g);
    if (i < Ranks && i != rank) {
        Word start = clock64();
        while (read_cell(f->fence[Phase]+i) != g) {
            if (clock64()-start > 14000000000ULL || read_cell(&f->error)) asm volatile("trap;");
            __nanosleep(128);
        }
    }
    __syncthreads();
    if (Phase && i == 0) *seq = g;
}

__global__ void ordered(const __nv_bfloat162* parts, __nv_bfloat162* output, int size, int pitch) {
    int j = blockIdx.x*blockDim.x+threadIdx.x;
    if (j >= size) return;
    float2 value = __bfloat1622float2(parts[j]);
    #pragma unroll
    for (int peer = 1; peer < Ranks; peer++) {
        float2 q = __bfloat1622float2(parts[j+peer*pitch]);
        value.x = __fadd_rn(value.x,q.x);
        value.y = __fadd_rn(value.y,q.y);
    }
    output[j] = __floats2bfloat162_rn(value.x,value.y);
}

#define TRY380(x) do { cudaError_t status = (x); if(status!=cudaSuccess) return int(status); } while(0)
int project(const Byte* x, const Byte* xs, const Byte* w, const Byte* ws,
            bf* y, Byte* scratch, int rows, cudaStream_t stream) {
    const int tiles = ((rows+15)/16)*(K/32);
    auto* xp = reinterpret_cast<uint4*>(scratch);
    auto* sp = reinterpret_cast<uint16_t*>(xp+tiles*32*Ranks);
    dim3 layout_grid((tiles+3)/4,1,Ranks);
    layout<<<layout_grid,128,0,stream>>>(reinterpret_cast<const U*>(x),xs,xp,sp,rows,K/32);
    TRY380(cudaPeekAtLastError());
    dim3 grid(N/64,(rows+63)/64,Ranks);
    product<2,2,2,2,1,1,1><<<grid,128,0,stream>>>(
        reinterpret_cast<const U*>(x),xs,reinterpret_cast<const uint4*>(w),
        reinterpret_cast<const uint16_t*>(ws),xp,sp,y,rows,N,K/32);
    return int(cudaPeekAtLastError());
}

int row_count(int m,int who,int span) {
    return min(span,m-who*span);
}
}

extern "C" size_t scratch380(int m) {
    using namespace row380;
    if(m<1280 || m>4096) return 0;
    size_t span = (m+7)/8;
    return Ranks*span*(K+K/32+2*N)+Ranks*((span+15)/16)*(K/32)*528;
}

extern "C" int rows380(const uint8_t* src,const uint8_t* scales,const uint8_t* w,const uint8_t* ws,
                       void* out, uint8_t* scratch, size_t capacity, void* dev,void* host,unsigned* seq,
                       int rank,int m,int stride,int policy,cudaStream_t stream) {
    using namespace row380;
    if(!src||!scales||!w||!ws||!out||!scratch||!dev||!host||!seq||rank<0||rank>=Ranks||
       m<1280||m>4096||policy<0||policy>4||capacity<scratch380(m)) return -1;
    int span=(m+7)/8, start=rank*span, valid=row_count(m,rank,span);
    if (m*(K+K/32)>stride || span*N*2>stride || valid<1 || stride%128) return -2;
    if ((uintptr_t(w)|uintptr_t(ws)|uintptr_t(scratch)|uintptr_t(out))&15) return -3;
    auto* h = static_cast<Byte*>(host)+HDR;
    auto* own = h+rank*stride;
    auto* flags = static_cast<Flags*>(dev);
    Byte* x = scratch;
    Byte* xs = x+Ranks*span*K;
    Byte* parts = xs+Ranks*span*(K/32);
    Byte* tmp = parts+Ranks*span*N*2;
    auto* target = static_cast<Byte*>(out);
    auto* local = target+start*N*2;
    TRY380(cudaMemcpyAsync(own,src,m*K,cudaMemcpyDeviceToHost,stream));
    TRY380(cudaMemcpyAsync(own+m*K,scales,m*(K/32),cudaMemcpyDeviceToHost,stream));
    barrier<0><<<1,32,0,stream>>>(flags,seq,rank);
    TRY380(cudaPeekAtLastError());
    if (span != valid) TRY380(cudaMemsetAsync(x,0,Ranks*span*(K+K/32),stream));
    for(int j=0;j<Ranks;j++) {
        int p = (rank+j)&7;
        bool mine = (p==rank);
        auto kind = mine ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
        const Byte* a = mine ? src : h+p*stride;
        const Byte* s = mine ? scales : h+p*stride+m*K;
        TRY380(cudaMemcpyAsync(x+p*span*K,a+start*K,valid*K,kind,stream));
        TRY380(cudaMemcpyAsync(xs+p*span*(K/32),s+start*(K/32),valid*(K/32),kind,stream));
    }
    barrier<1><<<1,32,0,stream>>>(flags,seq,rank);
    TRY380(cudaPeekAtLastError());
    int rc=project(x,xs,w,ws,reinterpret_cast<bf*>(parts),tmp,span,stream);
    if(rc) return rc;
    const int pairs=valid*N/2;
    ordered<<<(pairs+255)/256,256,0,stream>>>(reinterpret_cast<const __nv_bfloat162*>(parts),
            reinterpret_cast<__nv_bfloat162*>(local),pairs,span*N/2);
    TRY380(cudaPeekAtLastError());
    bool packed = policy>=3;
    auto* slot = packed ? h+start*N*2 : own;
    TRY380(cudaMemcpyAsync(slot,local,valid*N*2,cudaMemcpyDeviceToHost,stream));
    barrier<0><<<1,32,0,stream>>>(flags,seq,rank);
    TRY380(cudaPeekAtLastError());
    if (policy==3) {
        TRY380(cudaMemcpyAsync(target,h,m*N*2,cudaMemcpyHostToDevice,stream));
    } else if (policy==4) {
        int end=start+valid;
        if (start) TRY380(cudaMemcpyAsync(target,h,start*N*2,cudaMemcpyHostToDevice,stream));
        if (end<m) TRY380(cudaMemcpyAsync(target+end*N*2,h+end*N*2,(m-end)*N*2,cudaMemcpyHostToDevice,stream));
    } else {
        for(int j=0;j<Ranks;j++) {
            int p=policy==1 ? j : (rank+j)&7;
            if (p==rank && policy!=2) continue;
            int size=row_count(m,p,span)*N*2;
            TRY380(cudaMemcpyAsync(target+p*span*N*2,h+p*stride,size,cudaMemcpyHostToDevice,stream));
        }
    }
    barrier<1><<<1,32,0,stream>>>(flags,seq,rank);
    return int(cudaPeekAtLastError());
}
