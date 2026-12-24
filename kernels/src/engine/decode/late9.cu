// Immediate normalized input for a delayed HC layer. All terms used here
// come from the previous sublayer. Keep both original BF16 rounding sites
// and the 5 x 1024, 64-lane reduction order of this specific 5120-wide model.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
using bf=__nv_bfloat16;
using Pack=uint4;
struct alignas(16) Row {bf u[8];};
__device__ __forceinline__ Row vec(const bf* p){
    Row v;
    *reinterpret_cast<Pack*>(&v)=*reinterpret_cast<const Pack*>(p);
    return v;
}
__device__ __forceinline__ void put(bf* p,Row v){
    *reinterpret_cast<Pack*>(p)=*reinterpret_cast<Pack*>(&v);
}
__device__ __forceinline__ float f(bf x){return __bfloat162float(x);}
__device__ __forceinline__ bf b(float x){return __float2bfloat16_rn(x);}
constexpr int H=5120;
__device__ __forceinline__ Row prepare(const bf* x,const bf* r,
    const float* post,const float* comb,const float* pre,int col){
    Row src=vec(x+col), old[4], result;
    float val[8]={};
    #pragma unroll
    for(int i=0;i<4;i++)old[i]=vec(r+i*H+col);
    #pragma unroll
    for(int j=0;j<4;j++){
        #pragma unroll
        for(int t=0;t<8;t++){
            // The native SM89 binary multiplies the first residual term
            // before fusing the post contribution. Preserve that rounding.
            float a=__fmul_rn(comb[j],f(old[0].u[t]));
            a=__fmaf_rn(post[j],f(src.u[t]),a);
            #pragma unroll
            for(int k=1;k<4;k++)a=__fmaf_rn(comb[4*k+j],f(old[k].u[t]),a);
            val[t]=__fmaf_rn(pre[j],f(b(a)),val[t]);
        }
    }
    #pragma unroll
    for(int t=0;t<8;t++)result.u[t]=b(val[t]);
    return result;
}
template<int NT,int Style>
__global__ void instant(const bf* __restrict__ q,const bf* __restrict__ r,
             const float* __restrict__ pm,const float* __restrict__ cm,
             const float* __restrict__ pre,const bf* __restrict__ norm,bf* __restrict__ out,float eps){
    int row=blockIdx.x,t=threadIdx.x;
    __shared__ __align__(16) bf values[5120];
    __shared__ float sq[1024],work[64];
    __shared__ float factor;
    #pragma unroll
    for(int p=t;p<640;p+=NT)put(values+p*8,prepare(q+row*H,r+row*H*4,pm+row*4,cm+row*16,pre+row*4,p*8));
    __syncthreads();
    #pragma unroll
    for(int i=t;i<1024;i+=NT){
        float v=0.f;
        #pragma unroll
        for(int p=0;p<5;p++){
            float x=f(values[1024*p+i]);
            v=__fmaf_rn(x,x,v);
        }
        sq[i]=v;
    }
    __syncthreads();
    if(t<64){
        float v=0.f;
        #pragma unroll
        for(int i=0;i<8;i++){
            v+=sq[t*8+i];
            v+=sq[t*8+i+512];
        }
        work[t]=v;
    }
    __syncthreads();
    if(t<32){
        float v=work[t]+work[t+32];
        #pragma unroll
        for(int j=16;j>0;j>>=1)v+=__shfl_xor_sync(0xffffffffu,v,j);
        float u;
        if constexpr(Style==0)u=__fdiv_rn(v,float(H))+eps;
        if constexpr(Style==1)u=v*(1.f/float(H))+eps;
        if constexpr(Style==2)u=__fmul_rn(v,(1.f/float(H)))+eps;
        if constexpr(Style==3)u=__fdividef(v,float(H))+eps;
        if(!t)factor=rsqrtf(u);
    }
    __syncthreads();
    #pragma unroll
    for(int p=t;p<640;p+=NT){
        auto w=vec(norm+p*8);
        auto x=vec(values+p*8);
        #pragma unroll
        for(int i=0;i<8;i++)x.u[i]=b((f(x.u[i])*factor)*f(w.u[i]));
        put(out+row*H+p*8,x);
    }
}
extern "C" int hc_quick(const bf*x,const bf*r,const float*pm,const float*cm,const float*pre,
               const bf*norm,bf*y,int rows,int threads,int style,float eps,cudaStream_t st){
    if(rows<1||rows>16||!x||!r||!pm||!cm||!pre||!norm||!y||eps<=0||style<0||style>3)return -1;
    #define RUN(T,S) instant<T,S><<<rows,T,0,st>>>(x,r,pm,cm,pre,norm,y,eps)
    #define OPTION(T) case T: if(style==0){RUN(T,0);}else if(style==1){RUN(T,1);}else if(style==2){RUN(T,2);}else{RUN(T,3);}break
    switch(threads){OPTION(128);OPTION(256);OPTION(320);OPTION(512);OPTION(640);OPTION(1024);default:return -3;}
    return int(cudaPeekAtLastError());
}

