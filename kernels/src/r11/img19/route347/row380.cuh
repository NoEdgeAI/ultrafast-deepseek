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
