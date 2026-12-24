
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include "predict.cuh"
#include "read18.cuh"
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
__global__ void quant_recent18(const int* r,int* ids,int* experts,int* count,int n,
                         const uint4* x,uint4* dst,int vectors,RouteBook18 b){
    if(blockIdx.x==gridDim.x-1){update_history18(r,n,b);return;}
    if(blockIdx.x==0){
        do_group8(r,ids,experts,count,n);
    }else{
        int index=(blockIdx.x-1)*blockDim.x+threadIdx.x;
        if(index<vectors)dst[index]=convert_qdq(x[index]);
    }
}
extern "C" int recent18(const int* r,int* ids,int* experts,int* count,const void*x,void*y,int m,int threads,cudaStream_t stream,const RouteBook18* b){
    if(m<1||m>8||threads!=256||!ids||!r||!experts||!count||!x||!y||!b)return -1;
    if(!b->counts||!b->order||!b->prior||!b->enabled||b->amount<0||b->amount>96||
       (b->decay!=0&&b->decay!=2&&b->decay!=3))return -2;
    int n=m*640;
    quant_recent18<<<2+(n+threads-1)/threads,threads,0,stream>>>(r,ids,experts,count,m*6,(const uint4*)x,(uint4*)y,n,*b);
    return int(cudaPeekAtLastError());
}

static inline __device__ unsigned long long now18(){
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));
    return t;
}
template<bool ACTIVE>
__global__ void wait18(WarmList q,const int* flag,int delay,ReadBook18 b){
    if(blockIdx.x<3){
        if(!threadIdx.x){
            auto t=now18();
            while(now18()-t<static_cast<unsigned long long>(delay))__nanosleep(64);
        }
        return;
    }
    if(!((*flag)&1))return;
    if constexpr(ACTIVE){
        if(*b.enabled&&((*flag)&4)){
            history_read(q,blockIdx.x-3,gridDim.x-3,b);
            return;
        }
    }
    warm16(q,7,blockIdx.x-3,gridDim.x-3,((*flag)&4)!=0);
}
extern "C" int pause18(const WarmList*q,const int*flag,int delay,int blocks,const ReadBook18* b,cudaStream_t st){
    if(!q||!admissible(*q)||q->count-q->unused!=5||!flag||delay<1000||delay>60000||blocks<16||blocks>256)return -2;
    if(b){
        if(!valid18(*b))return -3;
        wait18<true><<<blocks+3,256,0,st>>>(*q,flag,delay,*b);
    }else wait18<false><<<blocks+3,256,0,st>>>(*q,flag,delay,ReadBook18{});
    return int(cudaPeekAtLastError());
}
