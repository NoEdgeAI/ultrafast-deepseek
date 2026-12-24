// Exact ordered router. Split K writes FP32 pieces in layout 4.
// Reduce in sequence before nonlinear transform. No rank approximation.
// The final comparison examines all 384 expert scores.
#include <cuda_runtime.h>
#include <cstdint>
#include <climits>
#include <cmath>

#include <cuda/atomic>
#include <cuda_fp8.h>
#include <cuda_bf16.h>
struct Book182{
    int*counts;int*order;const int*priority;const int*enabled;
    int decay;int amount;
};
static_assert(sizeof(Book182)==40);
struct Job182{
    const uint4*hidden;uint4*q;
    int*slots;int*experts;int*used;int*sync;
    Book182 book;
    int m;int mode;
};
static_assert(sizeof(Job182)==96);

namespace prep182 {
__device__ __forceinline__ void do_group8(const int* __restrict__ route,int* __restrict__ indices,
    int* __restrict__ experts,int* __restrict__ count,int n){
    int t=threadIdx.x,idx=t%32,warp=t/32;
    __shared__ unsigned mask[12];
    __shared__ unsigned occ[384][2];
    if(t<12)mask[t]=0;
    for(int i=t;i<384;i+=blockDim.x){occ[i][0]=0;occ[i][1]=0;}
    for(int i=t;i<n*8;i+=blockDim.x)indices[i]=n;
    if(t<n)experts[t]=-1;
    __syncthreads();
    int id=t<n?route[t]:-1;
    if(id>=0&&id<384){
        atomicOr(mask+(id>>5),1u<<(id&31));
        atomicOr(&occ[id][warp],1u<<idx);
    }
    __syncthreads();
    if(t>=64)return;
    // Warp-wide exclusive rank of each expert in ascending order.
    int v=idx<12?__popc(mask[idx]):0;
    #pragma unroll
    for(int d=1;d<16;d*=2){
        int y=__shfl_up_sync(0xffffffffu,v,d);
        if(idx>=d)v+=y;
    }
    if(t==11)*count=v*8;
    int start=__shfl_sync(0xffffffffu,v,max((id>>5)-1,0));
    if(t<n&&id>=0&&id<384){
        int y=(id<32?0:start)+__popc(mask[id>>5]&((1u<<(id&31))-1u));
        int k=(warp?__popc(occ[id][0]):0)+__popc(occ[id][warp]&((1u<<idx)-1u));
        if(k==0)experts[y]=id;
        if(k<8)indices[y*8+k]=t;
    }
}
__device__ __forceinline__ uint4 convert_qdq(uint4 v) {
    unsigned peak=0;
    #pragma unroll
    for(int i=0;i<8;i++)peak=max(peak,(unsigned)reinterpret_cast<unsigned short*>(&v)[i]&32767u);
    peak=max(peak,__shfl_xor_sync(~0u,peak,1));
    peak=max(peak,__shfl_xor_sync(~0u,peak,2));
    int se=max(105,int(peak>>7)-8+int((peak&127)>96));
    float inverse=__int_as_float((254-se)<<23);
    float scale=__int_as_float(se<<23);
    uint4 out;
    #pragma unroll
    for(int j=0;j<4;j++){
        auto pair=__bfloat1622float2(reinterpret_cast<__nv_bfloat162*>(&v)[j]);
        pair.x*=inverse;pair.y*=inverse;
        auto packed=__nv_cvt_float2_to_fp8x2(pair,__NV_SATFINITE,__NV_E4M3);
        __half2 h=__nv_cvt_fp8x2_to_halfraw2(packed,__NV_E4M3);
        auto deq=__half22float2(h);
        reinterpret_cast<__nv_bfloat162*>(&out)[j]=__floats2bfloat162_rn(deq.x*scale,deq.y*scale);
    }
    return out;
}

constexpr unsigned FULL=0xffffffffu;
__device__ __forceinline__ int code(float a){
    int u=__float_as_int(isnan(a)?-1.e30f:(a==0.f?0.f:a));
    return u^((u>>31)&0x7fffffff);
}
__device__ __forceinline__ float weight(float s){
    float x=__fadd_rn(fmaxf(s,0.f),log1pf(expf(-fabsf(s)))),out;
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(out):"f"(x));return out;
}
__device__ __forceinline__ float scaled(float x,float sum){
    float ratio,divisor=sum>0.f?sum:1.f;
    asm("div.full.f32 %0, %1, %2;":"=f"(ratio):"f"(1.5f),"f"(divisor));
    return __fmul_rn(x,ratio);
}
template<typename ID>
__device__ __forceinline__ void finish(const int*choice,const float*values,float*coef,ID*top){
    int t=threadIdx.x&31;
    int best=t<6?choice[t]:0;
    float v=t<6?values[best]:0.f,total=v;
    #pragma unroll
    for(int p=4;p;p>>=1)total=__fadd_rn(total,__shfl_xor_sync(FULL,total,p));
    if(t<6){coef[t]=scaled(v,total);top[t]=ID(best);}
}

// Each warp addresses up to 32 top-six entries. A bitmask marks
// occurrences, so both the stable within-expert order and visit counts
// can be recovered exactly from the two warp masks.
template<int Style>
__device__ __forceinline__ void complete182(const int*route,Job182 z){
    int t=threadIdx.x,idx=t&31,lane=t/32,n=z.m*6;
    __shared__ unsigned mask[12],seen[2][384],score[384];
    if(t<12)mask[t]=0;
    #pragma unroll
    for(int i=0;i<3;i++){seen[0][t+128*i]=0;seen[1][t+128*i]=0;}
    if(t<n)z.experts[t]=-1;
    for(int i=t;i<n*8;i+=128)z.slots[i]=n;
    int id=t<n?route[t]:-1;
    __syncthreads();
    if(t<64){
        if constexpr(Style&1){
            unsigned matches=__match_any_sync(FULL,id);
            if(unsigned(id)<384u&&idx==__ffs(matches)-1){
                atomicOr(mask+(id>>5),1u<<(id&31));seen[lane][id]=matches;
            }
        }else if(unsigned(id)<384u){
            atomicOr(mask+(id>>5),1u<<(id&31));
            atomicOr(seen[lane]+id,1u<<idx);
        }
    }
    __syncthreads();
    if(t<64){
        int v=idx<12?__popc(mask[idx]):0;
        #pragma unroll
        for(int d=1;d<16;d*=2){
            int u=__shfl_up_sync(FULL,v,d);
            if(idx>=d)v+=u;
        }
        if(t==11)*z.used=v*8;
        int start=__shfl_sync(FULL,v,max((id>>5)-1,0));
        if(unsigned(id)<384u){
            int pos=(id<32?0:start)+__popc(mask[id>>5]&((1u<<(id&31))-1u));
            int rc=(lane?__popc(seen[0][id]):0)+__popc(seen[lane][id]&((1u<<idx)-1u));
            if(!rc)z.experts[pos]=id;
            if(rc<8)z.slots[pos*8+rc]=t;
        }
    }
    Book182 b=z.book;
    if(!*b.enabled)return;
    #pragma unroll
    for(int i=0;i<3;i++){
        int e=t+i*128;
        unsigned freq=__popc(seen[0][e])+__popc(seen[1][e]);
        unsigned h=(unsigned(b.decay)*unsigned(b.counts[e])>>2)+8u*freq;
        b.counts[e]=int(h);
        if constexpr(Style&2)score[e]=((unsigned(b.priority[e])+h*unsigned(b.amount))<<9)|(383-e);
    }
    if constexpr(Style&2){
        __syncthreads();
        if(t>=32)return;
        unsigned keys[12];
        #pragma unroll
        for(int i=0;i<12;i++)keys[i]=score[32*i+t];
        #pragma unroll
        for(int j=0;j<5;j++){
            unsigned win=0;
            #pragma unroll
            for(int i=0;i<12;i++)win=max(win,keys[i]);
            win=__reduce_max_sync(FULL,win);
            if(!t)b.order[j]=383-int(win&511u);
            #pragma unroll
            for(int i=0;i<12;i++)if(keys[i]==win)keys[i]=0;
        }
    }
}

template<int Rule>
__global__ __launch_bounds__(128,1) void all(const float*__restrict__ tmp,float*__restrict__ dst,
      const float*__restrict__ original,const float*__restrict__ other,
      const int*__restrict__ input,float*__restrict__ coeff,int*__restrict__ selected,int image,Job182 job){
    constexpr int Groups=3,Style=0;
    constexpr int T=384/Groups;
    static_assert(T%32==0);
    const int row=blockIdx.x,t=threadIdx.x,l=t&31;
    if(row>=job.m){
        int i=(row-job.m)*128+t;
        if(i<640*job.m)job.q[i]=convert_qdq(job.hidden[i]);
        return;
    }
    tmp+=row*6144;dst+=row*384;
    const float* b=original;
    if(other){
       const int code0=input[row];
       if(code0>=image&&code0<image+5)b=other;
    }
    __shared__ float values[384];
    __shared__ int keys[384],ids[384],picked[6];
    #pragma unroll
    for(int i=0;i<Groups;i++){
        int j=t+i*T;
        float p=0.f;
        #pragma unroll
        for(int k=0;k<16;k++)p=__fadd_rn(p,tmp[j+384*k]);
        dst[j]=p;
        float y=weight(p);
        values[j]=y;
        int key=code(__fadd_rn(y,b[j]));
        if constexpr(Style==0){keys[j]=key;}
        if constexpr(Style==1){
            int w=j>>5;
            #pragma unroll
            for(int a=0;a<6;a++){
                int win=__reduce_max_sync(FULL,key);
                int ix=__ffs(__ballot_sync(FULL,win==key))-1;
                if(l==ix){
                    keys[w*6+a]=key;ids[w*6+a]=j;key=INT_MIN;
                }
            }
        }
        if constexpr(Style==2){
            int w=j>>5;
            #pragma unroll
            for(int a=0;a<6;a++){
                int win=__reduce_max_sync(FULL,key);
                int ix=__ffs(__ballot_sync(FULL,win==key))-1;
                if(l==ix){keys[a*12+w]=key;ids[a*12+w]=j;key=INT_MIN;}
            }
        }
    }
    __syncthreads();
    if(t<32){
    if constexpr(Style==0){
        int list[12];
        #pragma unroll
        for(int q=0;q<12;q++)list[q]=keys[q*32+l];
        #pragma unroll
        for(int a=0;a<6;a++){
            int k=INT_MIN;
            #pragma unroll
            for(int q=0;q<12;q++)k=max(k,list[q]);
            int win=__reduce_max_sync(FULL,k);
            int ix=384;
            #pragma unroll
            for(int q=0;q<12;q++)ix=min(ix,list[q]==win?q*32+l:384);
            int id=__reduce_min_sync(FULL,ix);
            if(l==a)picked[a]=id;
            #pragma unroll
            for(int q=0;q<12;q++)if(q*32+l==id)list[q]=INT_MIN;
        }
    }else{
        int offset=(Style==1?6*l:l);
        int k=l<12?keys[offset]:INT_MIN;
        int ix=l<12?ids[offset]:384;
        #pragma unroll
        for(int a=0;a<6;a++){
            int win=__reduce_max_sync(FULL,k);
            int owner=__ffs(__ballot_sync(FULL,win==k))-1;
            int id=__shfl_sync(FULL,ix,owner);
            if(l==a)picked[a]=id;
            if(a<5&&l==owner){
              offset+=Style==1?1:12;
              k=keys[offset];ix=ids[offset];
            }
        }
    }
    __syncwarp();
    finish<int>(picked,values,coeff+row*6,selected+row*6);
    }
    __syncthreads();
    __shared__ int last;
    if(!t){
        cuda::atomic_ref<int,cuda::thread_scope_device> counter(*job.sync);
        int old=counter.fetch_add(1,cuda::memory_order_acq_rel);
        last=(old==job.m-1);
    }
    __syncthreads();
    if(!last)return;
    if(!t){
        cuda::atomic_ref<int,cuda::thread_scope_device> counter(*job.sync);
        counter.store(0,cuda::memory_order_release);
    }
    complete182<Rule>(selected,job);
}

template<int Rule>
__global__ void only(const int*ids,Job182 job){
    if(!blockIdx.x){complete182<Rule>(ids,job);return;}
    int i=(blockIdx.x-1)*128+threadIdx.x;
    if(i<640*job.m)job.q[i]=convert_qdq(job.hidden[i]);
}
}
extern "C" int route182(const float*tmp,float*y,const float*b,const float*other,const int*t,
       float*coef,int*ids,int image,const Job182*desc,int level,cudaStream_t st){
    if(!ids||!desc||level<0||level>7)return -8;
    Job182 z=*desc;int m=z.m;
    if(m<4||m>8||!z.hidden||!z.q||!z.slots||!z.experts||!z.used||!z.sync||!z.book.counts||!z.book.order||
        !z.book.priority||!z.book.enabled||((uintptr_t(z.hidden)|uintptr_t(z.q))&15u))return -7;
    if(level>=4&&(!tmp||!y||!b||(other&&!t)||!coef||image<=0))return -9;
    #define RUN(R) case R: if(level<4)prep182::only<R><<<1+5*m,128,0,st>>>(ids,z); \
      else prep182::all<R><<<m+5*m,128,0,st>>>(tmp,y,b,other,t,coef,ids,image,z);break
    switch(level&3){
        RUN(0); RUN(1); RUN(2); RUN(3);
    }
    #undef RUN
    return cudaPeekAtLastError();
}
