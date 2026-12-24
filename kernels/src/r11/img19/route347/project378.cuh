// The first CTAs to acquire tickets produce all attention rows. Consumers
// prefetch their FP8 columns and join only the K slice they read. A prior
// launch on the same graph stream has released each ticket exactly once.
#include <cuda/atomic>
#include "engine.cuh"

namespace ridge378 {
using Count=unsigned long long;

__device__ __forceinline__ uint2 fetch(const uint2* source) {
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(v.x),"=r"(v.y) : "l"(source) : "memory");
    return v;
}

template<int Prefetch,int Layout,int Clear,int S>
__global__ __launch_bounds__(128) void together(V41MergeParams params, const unsigned* x,
      const uint2* weights,const unsigned char* scales,float4* tmp, Count* counters) {
    const int t=threadIdx.x;
    const int m=params.num_tokens;
    const int producers=16*m;
    __shared__ unsigned task,step;
    if(!t) {
        if constexpr(Clear) {
            task=atomicAdd(reinterpret_cast<unsigned*>(counters),1u);
            step=1;
        } else {
            Count ticket=atomicAdd(counters,1ull);
            Count cycle=ticket/(producers+128u);
            task=unsigned(ticket-cycle*(producers+128u));
            step=unsigned(cycle+1);
        }
    }
    __syncthreads();
    int index=task;
    if(index<producers) {
        int head=index/(2*m);
        int chunk=index-head*2*m;
        combine378<S,128,true>(params,chunk/2,head,chunk%2);
        __syncthreads();
        if(!t) {
            cuda::atomic_ref<unsigned,cuda::thread_scope_device> signal(
                *reinterpret_cast<unsigned*>(counters+1+head));
            signal.fetch_add(1u,cuda::memory_order_acq_rel);
        }
        return;
    }
    int job=index-producers;
    int head=Layout==0?job%8:job/16;
    int pack=Layout==0?job/8:job%16;
    int lane=t&31;
    int tile=pack*4+t/32;
    int base=(tile*256+head*32)*32+lane;
    uint2 regs[Prefetch?Prefetch:1];
    #pragma unroll
    for (int k=0;k<Prefetch;k++) regs[k]=fetch(weights+base+k*32);
    auto scale=*(const uint4*)(scales+(tile/2)*128+head*16);
    __syncthreads();
    if(!t) {
        cuda::atomic_ref<unsigned,cuda::thread_scope_device> signal(
            *reinterpret_cast<unsigned*>(counters+1+head));
        unsigned expected=unsigned(step)*unsigned(2*m);
        Count start=clock64();
        while(signal.load(cuda::memory_order_acquire)!=expected) {
            if(clock64()-start>1000000000ull) {
                atomicExch(counters+9,1ull);
                break;
            }
            __nanosleep(50);
        }
    }
    __syncthreads();
    const int row=lane/4,sub=lane%4;
    const unsigned* data=x+row*2048+head*256+sub;
    float4 acc={0.f,0.f,0.f,0.f};
    #pragma unroll
    for(int j=0;j<16;j++){
        const int k=2*j;
        uint2 a,b;
        if(k<Prefetch) {
            a=regs[k];
            b=regs[k+1];
        } else {
            a=fetch(weights+base+k*32);
            b=fetch(weights+base+k*32+32);
        }
        unsigned factor=(112u+unsigned(reinterpret_cast<const unsigned char*>(&scale)[j]))*0x00800080u;
        uint2 u{},v{};
        if(row<m) {
            u=make_uint2(data[16*j],data[16*j+4]);
            v=make_uint2(data[16*j+8],data[16*j+12]);
        }
        acc=product(restore4(a,factor),u,acc);
        acc=product(restore4(b,factor),v,acc);
    }
    tmp[(tile*8+head)*32+lane]=acc;
}

template<int S>
static int launch(V41MergeParams p, bf16* out,const void* w,const unsigned char* scales,
                  float4* tmp,Count* counters,int option,cudaStream_t stream) {
    int m=p.num_tokens;
    if (option<0 || option>=16 || !counters || uintptr_t(counters)%8 ||
            !out || !w || !scales || !tmp || uintptr_t(w)%8 || uintptr_t(scales)%16)
        return -2;
    if(option&8) {
        auto err=cudaMemsetAsync(counters,0,9*sizeof(Count),stream);
        if(err)return int(err);
    }
    #define FIRE378(I,PRE,ORDER,CLEAR) case I: \
       together<PRE,ORDER,CLEAR,S><<<16*m+128,128,0,stream>>>(p,(const unsigned*)out, \
       (const uint2*)w,scales,tmp,counters);break
    switch(option) {
        FIRE378(0,0,0,0);FIRE378(1,8,0,0);FIRE378(2,16,0,0);FIRE378(3,32,0,0);
        FIRE378(4,0,1,0);FIRE378(5,8,1,0);FIRE378(6,16,1,0);FIRE378(7,32,1,0);
        FIRE378(8,0,0,1);FIRE378(9,8,0,1);FIRE378(10,16,0,1);FIRE378(11,32,0,1);
        FIRE378(12,0,1,1);FIRE378(13,8,1,1);FIRE378(14,16,1,1);FIRE378(15,32,1,1);
    }
    #undef FIRE378
    return int(cudaPeekAtLastError());
}
}

extern "C" int fused378(const bf16* partial,const float* lse,const int64_t* positions,
        const float* cs,bf16* out,const void* w,const unsigned char* scales,float4* tmp,
        ridge378::Count* counters,int m,int height,int option,cudaStream_t stream) {
    if(m<4||m>8||height<1||!partial||!lse||!positions||!cs)return -1;
    int splits=m==8?16:40;
    V41EpilogueParams epilogue{positions,cs,out,64,height,m,0,8};
    V41MergeParams p{partial,lse,nullptr,splits*4096,4096,512,splits*8,8,1,4096,512,m,8,splits,epilogue};
    if(option==-1)
        return splits==40?r13::launch<40>(2,m,p,stream):r13::launch<16>(2,m,p,stream);
    return splits==40 ? ridge378::launch<40>(p,out,w,scales,tmp,counters,option,stream)
                      : ridge378::launch<16>(p,out,w,scales,tmp,counters,option,stream);
}
