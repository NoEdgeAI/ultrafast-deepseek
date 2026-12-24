// Single-device exact Markov walk. In this laboratory harness the seven
// external winners stand for the rest of TP8. No serving state, no IPC.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <stdint.h>
#include <math_constants.h>
namespace cg=cooperative_groups;
namespace persistent327 {
using bf=__nv_bfloat16;
constexpr int COL=16384,V=129280;
struct Winner {float score;int id;};
struct Input {
    const bf* matrix;
    const bf* table;
    const bf* base;
    const float* noise;
    const Winner* outside;
    const int* anchor;
    const int* limit;
    int rank;
    bf* cache;
    int* draws;
    Winner* best;
};
__device__ __forceinline__ Winner earlier(Winner a,Winner b){
    return b.score>a.score||(b.score==a.score&&b.id<a.id)?b:a;
}
__device__ __forceinline__ Winner reduce(Winner v,int last){
    #pragma unroll
    for(int j=16;j>=1;j/=2){
        Winner t;
        t.score=__shfl_down_sync(~0u,v.score,j);
        t.id=__shfl_down_sync(~0u,v.id,j);
        if(j>=last)v=earlier(v,t);
    }
    return v;
}
template<int LOAD,int ACCESS>
__global__ void __launch_bounds__(1024,1) walk(Input a) {
    const int t=threadIdx.x,lane=t&7,local=t>>3;
    const int row=blockIdx.x*128+local;
    const int global=a.rank*COL+row;
    const int n=*a.limit;
    const bool valid=global<V;
    auto g=cg::this_grid();
    __shared__ Winner pack[32];
    __shared__ uint4 staging[32];
    uint4 w[4];
    const uint4 *at=(const uint4*)(a.matrix+row*256+lane*32);
    #pragma unroll
    for(int j=0;j<4;j++)w[j]=valid?at[j]:make_uint4(0,0,0,0);
    #pragma unroll 1
    for(int i=0;i<n;i++){
        int prev=i?a.draws[i-1]:*a.anchor;
        const uint4 *emb=(const uint4*)(a.table+prev*256);
        if constexpr(LOAD){
            if(t<32) staging[t]=emb[t];
            __syncthreads();
            emb=staging;
        }
        uint4 b[4];
        #pragma unroll
        for(int j=0;j<4;j++)b[j]=emb[lane*4+j];
        float acc=0.f;
        #pragma unroll
        for(int j=0;j<32;j++){
            acc=__fmaf_rn(__bfloat162float(reinterpret_cast<bf*>(w)[j]),
                           __bfloat162float(reinterpret_cast<bf*>(b)[j]),acc);
        }
        #pragma unroll
        for(int j=4;j;j/=2)acc=__fadd_rn(acc,__shfl_xor_sync(~0u,acc,j,8));
        Winner cand={-CUDART_INF_F,global};
        if(!lane&&valid){
            int idx=i*COL+row;
            bf q=__float2bfloat16_rn(__fadd_rn(acc,__bfloat162float(a.base[idx])));
            a.cache[idx]=q;
            cand.score=__fadd_rn(__bfloat162float(q),a.noise[idx]);
        }
        cand=reduce(cand,8);
        if(!(t&31))pack[t>>5]=cand;
        __syncthreads();
        if(t<32){
            Winner b=reduce(pack[t],1);
            if(!t)a.best[blockIdx.x]=b;
        }
        g.sync();
        if(blockIdx.x==0&&t<32){
            Winner v=a.best[t];
            #pragma unroll
            for(int j=1;j<4;j++)v=earlier(v,a.best[t+32*j]);
            v=reduce(v,1);
            if(!t){
                Winner z=earlier(v,a.outside[i]);
                a.draws[i]=z.score>-CUDART_INF_F?z.id:0;
                a.best[128+i]=z;
            }
        }
        // Winner is published before any block reads the next embedding.
        if(i+1<n)g.sync();
    }
}
template<int S> int launch(Input a,cudaStream_t st,bool check){
    if(check){
        int sm=-1,dev=-1,ok=0,count=-1;
        if(cudaGetDevice(&dev)!=cudaSuccess)return -32;
        if(cudaDeviceGetAttribute(&ok,cudaDevAttrCooperativeLaunch,dev)!=cudaSuccess||!ok)return -33;
        if(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,dev)!=cudaSuccess)return -34;
        auto err=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&count,walk<S,0>,1024,0);
        if(err!=cudaSuccess)return (int)err;
        if(sm*count<128)return -35;
        return 0;
    }
    void* args[]={&a};
    return (int)cudaLaunchCooperativeKernel((const void*)walk<S,0>,dim3(128),dim3(1024),args,0,st);
}
}
extern "C" int resident327(const void* matrix,const void* table,const void* base,const void* noise,
    const void* outside,const void* anchor,const void* limit,void* cache,void* draws,void* best,
    int rank,int mode,int dry,cudaStream_t st) {
    using namespace persistent327;
    if(!matrix||!table||!base||!noise||!outside||!anchor||!limit||!cache||!draws||!best||
       rank<0||rank>7||mode<0||mode>1)return -1;
    Input a{(const bf*)matrix,(const bf*)table,(const bf*)base,(const float*)noise,(const Winner*)outside,
           (const int*)anchor,(const int*)limit,rank,(bf*)cache,(int*)draws,(Winner*)best};
    return mode?launch<1>(a,st,dry):launch<0>(a,st,dry);
}
