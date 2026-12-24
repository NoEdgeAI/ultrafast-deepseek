#include "guard.cu"
// Markov score for one TP vocabulary slice. Same ordered lane reduction
// as the installed candidate dot. Full per-token BF16 score is cached.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
using bf=__nv_bfloat16;
template<int CT,int LANES>
__global__ void dot_limit(const bf* __restrict__ w,const bf* __restrict__ emb,
    const bf* __restrict__ base,bf* __restrict__ cache,int n,const int*gate,int i) {
    if(i>=*gate){
        int j=blockIdx.x*CT+threadIdx.x;
        if(j<n/8)reinterpret_cast<uint4*>(cache)[j]=make_uint4(0xff80ff80u,0xff80ff80u,0xff80ff80u,0xff80ff80u);
        return;
    }
    int t=blockIdx.x*CT+threadIdx.x;
    int row=t/LANES,lane=t%LANES;
    if(row>=n)return;
    constexpr int L=32/LANES;
    uint4 a[L],b[L];
    #pragma unroll
    for(int j=0;j<L;j++){
        a[j]=reinterpret_cast<const uint4*>(w+row*256)[lane*L+j];
        b[j]=reinterpret_cast<const uint4*>(emb)[lane*L+j];
    }
    float acc=0.f;
    #pragma unroll
    for(int j=0;j<256/LANES;j++){
        acc=__fmaf_rn(__bfloat162float(reinterpret_cast<bf*>(a)[j]),
                      __bfloat162float(reinterpret_cast<bf*>(b)[j]),acc);
    }
    #pragma unroll
    for(int j=LANES/2;j;j/=2)acc=__fadd_rn(acc,__shfl_xor_sync(~0u,acc,j,LANES));
    if(!lane)cache[row]=__float2bfloat16_rn(__fadd_rn(acc,__bfloat162float(base[row])));
}

extern "C" int score_limit(const bf*w,const bf*e,const bf*v,bf*out,const int*gate,int n,int i,cudaStream_t st){
    if(i<3||i>6||!w||!e||!v||!out||!gate||(n!=16384&&n!=14592))return -52;
    dot_limit<128,8><<<(n*8+127)/128,128,0,st>>>(w,e,v,out,n,gate,i);
    return int(cudaPeekAtLastError());
}
// 1 warp. Each rank writes exactly one system-release, naturally aligned
// 64-bit packet. Other ranks only perform matching ordinary acquire loads.
// There are no read/modify/write operations across processors.
#include <cuda_runtime.h>
#include <stdint.h>
#include <math_constants.h>
using U=unsigned long long;
namespace pick {
__device__ __forceinline__ void post(U*cell,U v){
    asm volatile("st.release.sys.global.u64 [%0], %1;"::"l"(cell),"l"(v):"memory");
}
__device__ __forceinline__ U read(const U*cell){
    U value;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];":"=l"(value):"l"(cell):"memory");
    return value;
}
// Earlier block wins ties. The group or block index is not the token.
__device__ __forceinline__ void choose(float& score,int& order,int& id){
    const unsigned mask=0xffffffffu;
    #pragma unroll
    for(int d=16;d;d>>=1){
        float other=__shfl_xor_sync(mask,score,d);
        int q=__shfl_xor_sync(mask,order,d);
        int j=__shfl_xor_sync(mask,id,d);
        bool keep=score>other||(score==other&&order<q);
        if(!keep){score=other;order=q;id=j;}
    }
}
template<int N,int G>
__global__ void winner(const float* __restrict__ src,const int*slot,void*out,U*h,
                       unsigned*seq,int rank,int width,int delay,const int*gate,int pos){
    if(*gate<=pos){
        if(!threadIdx.x){
            if(width==4)*((int*)out)=0;else *((long long*)out)=0;
        }
        return;
    }
    int tx=threadIdx.x;
    unsigned counter=*((volatile unsigned*)seq)+1;
    int parity=counter&1;
    unsigned epoch=counter&32767u;
    float score=src[tx];
    int word=int(src[32+tx]),index=tx;
    // Valid finite and -inf logits only. Never let a NaN win silently.
    if(__any_sync(0xffffffff,isnan(score)))asm volatile("trap;");
    choose(score,index,word);
    // Two banks are necessary. Before reusing k-2 every rank must have
    // posted k-1, so all k-2 readers have finished. Epoch wraps every 32768
    // requests to this kernel while each bank advances every two requests.
    U*bank=h+128*parity;
    U data=(U(epoch)<<49)|(U(word&131071)<<32)|__float_as_uint(score);
    __syncwarp();
    if(!tx){
        post(bank+rank*G,data);
        *seq=counter;
    }
    __syncwarp();
    U packet=0;
    if(tx<N){
        if(tx==rank)packet=data;
        else{
            auto start=clock64();
            for(;;){
                packet=read(bank+tx*G);
                if(unsigned(packet>>49)==epoch)break;
                if(clock64()-start>5000000000ULL)asm volatile("trap;");
                if(delay)__nanosleep(delay);
            }
        }
    }
    index=tx;
    score=tx<N?__uint_as_float(unsigned(packet)):-CUDART_INF_F;
    word=int((packet>>32)&131071);
    choose(score,index,word);
    if(!tx){
        int result=*slot>=0&&score>-CUDART_INF_F?word:0;
        if(width==4)*((int*)out)=result;
        else *((long long*)out)=result;
    }
}
}

extern "C" int ballot_limit(const float*src,const int*slot,void*out,U*h,unsigned*q,const int*gate,
                           int rank,int width,int pos,cudaStream_t st){
    if(!src||!slot||!out||!h||!q||!gate||uintptr_t(h)%128||(width!=4&&width!=8)||
        rank<0||rank>7||pos<3||pos>6)return -53;
    pick::winner<8,16><<<1,32,0,st>>>(src,slot,out,h,q,rank,width,0,gate,pos);
    return int(cudaPeekAtLastError());
}
