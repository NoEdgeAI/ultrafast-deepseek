// Markov score for one TP vocabulary slice. Same ordered lane reduction
// as the installed candidate dot. Full per-token BF16 score is cached.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
using bf=__nv_bfloat16;
template<int CT,int LANES>
__global__ void dot_full(const bf* __restrict__ w,const bf* __restrict__ emb,
    const bf* __restrict__ base,bf* __restrict__ cache,int n) {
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
#define RUN(T,L) dot_full<T,L><<<(n*L+T-1)/T,T,0,st>>>(w,e,v,out,n)
#define X(T) case T: if(lanes==8){RUN(T,8);}else if(lanes==16){RUN(T,16);}else if(lanes==32){RUN(T,32);}else return -2;break
extern "C" int score_dense(const bf*w,const bf*e,const bf*v,bf*out,int n,int ct,int lanes,cudaStream_t st){
    if(n<=0||n>129280||n%32||!w||!e||!v||!out)return -1;
    switch(ct){X(64);X(128);X(256);default:return -2;}
    return int(cudaPeekAtLastError());
}
