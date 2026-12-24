#include "short_marlin.cuh"
#include <cuda_fp8.h>
using namespace MARLIN_NAMESPACE_NAME;
using bf=__nv_bfloat16;
#define SELECT(M) ShortMarlin<M,1125899906909960l,562949953487106l,1125899906909960l,2814749767106568l,128,1,8,4,true,4,2,false>
#define FIRE(M) case M: SELECT(M)<<<384,128,32768,stream>>>((const int4*)x,(const int4*)w,(int4*)y,(int4*)tmp,nullptr,nullptr,(const int4*)sc,nullptr,nullptr,nullptr,sorted,exp,pad,route,one,false,k/32,m,n,k,locks,false,false,true);break
extern "C" int gemm(const void*x,const void*w,const void*sc,void*y,void*tmp,int*locks,
        const int* sorted,const int*exp,const int*pad,const float*route,
        int m,int n,int k,int one,int mode,cudaStream_t stream){
    bool down=mode>=1&&mode<=3;
    if(m<=0||m>48||one!=(down?1:6)||n!=(down?5120:640)||k!=(down?320:5120))return -1;
    switch(mode){FIRE(0);FIRE(1);FIRE(2);FIRE(3);FIRE(4);FIRE(5);FIRE(6);default:return -2;}
    return int(cudaPeekAtLastError());
}
// One block, <=48 slots. Ids are unique inside each top-k row, so one
// 8-token tile suffices per expert. Make both sorts deterministic.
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
__global__ void group8(const int* r,int* ids,int* experts,int* count,int n) {
    do_group8(r,ids,experts,count,n);
}
extern "C" int align8(const int* route,int* indices,int* experts,int* count,int n,int threads,cudaStream_t stream){
    if(n<1||n>48||threads<64||threads>768)return -1;
    group8<<<1,threads,0,stream>>>(route,indices,experts,count,n);
    return int(cudaPeekAtLastError());
}

// In the same launch, align the expert slots and do the original BF16
// -> MXFP8(E4M3, 32 elements per scale) -> BF16 activation conversion.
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
__global__ void quant_group8(const int* r,int* ids,int* experts,int* count,int n,
                         const uint4* x,uint4* dst,int vectors){
    if(blockIdx.x==0){
        do_group8(r,ids,experts,count,n);
    }else{
        int index=(blockIdx.x-1)*blockDim.x+threadIdx.x;
        if(index<vectors)dst[index]=convert_qdq(x[index]);
    }
}
extern "C" int init8(const int* r,int* ids,int* experts,int* count,const void*x,void*y,int m,int threads,cudaStream_t stream){
    if(m<1||m>8||threads<64||threads%32||threads>512)return -1;
    int n=m*640;
    quant_group8<<<1+(n+threads-1)/threads,threads,0,stream>>>(r,ids,experts,count,m*6,(const uint4*)x,(uint4*)y,n);
    return int(cudaPeekAtLastError());
}
