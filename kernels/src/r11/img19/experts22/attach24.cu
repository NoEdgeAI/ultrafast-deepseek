
#include "scaleattach24.cuh"
#include <cuda_bf16.h>
using namespace MARLIN_NAMESPACE_NAME;
using u=unsigned;
using bf=__nv_bfloat16;
__device__ __forceinline__ unsigned restore24(u word,bool second){
    const u mask=0x0f0f0f0fu,bias=0x10101010u;
    u x=(word>>(second?4:0))&mask;
    return x+7u*((x+mask)&bias);
}
__global__ void unpack_range24(const uint4*__restrict__ x,uint4*__restrict__ y,int n){
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    if(i>=n)return;
    uint4 a=x[i];
    y[2*i]=make_uint4(restore24(a.x,false),restore24(a.x,true),restore24(a.y,false),restore24(a.y,true));
    y[2*i+1]=make_uint4(restore24(a.z,false),restore24(a.z,true),restore24(a.w,false),restore24(a.w,true));
}
__device__ __forceinline__ u store_pair24(u a,u b,int&bad){
    u x=a&0x0f0f0f0fu,y=(b&0x0f0f0f0fu)<<4;
    u z=x|y;
    bad|=(a!=restore24(z,false)||b!=restore24(z,true));
    return z;
}
__global__ void pack_range24(const uint4*__restrict__ x,uint4*__restrict__ y,int*bad,int n){
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    if(i>=n)return;
    uint4 a=x[2*i],b=x[2*i+1];
    int wrong=0;
    u q=store_pair24(a.x,a.y,wrong);
    u r=store_pair24(a.z,a.w,wrong);
    u s=store_pair24(b.x,b.y,wrong);
    u t=store_pair24(b.z,b.w,wrong);
    y[i]=make_uint4(q,r,s,t);
    if(wrong)atomicOr(bad,1);
}
extern "C" int nibble24(const void*src,void*out,int*bad,int bytes,int pack,cudaStream_t st){
    if(!src||!out||src==out||(pack&&!bad)||(bytes!=39321600&&bytes!=19660800)||
          (reinterpret_cast<uintptr_t>(src)|reinterpret_cast<uintptr_t>(out))%16)return -1;
    int n=bytes/32;
    if(pack)pack_range24<<<(n+255)/256,256,0,st>>>((const uint4*)src,(uint4*)out,bad,n);
    else unpack_range24<<<(n+255)/256,256,0,st>>>((const uint4*)src,(uint4*)out,n);
    return int(cudaPeekAtLastError());
}
#define BUILD24(S,M,N,K) ShortScale24<S,M,1125899906909960l,562949953487106l,1125899906909960l,2814749767106568l,128,1,N,K,true,4,2,false>
#define ARG24 (const int4*)x,(const int4*)w,(int4*)y,(int4*)tmp,nullptr,nullptr,(const int4*)sc,nullptr,nullptr,nullptr,sorted,exp,pad,route,one,false,k/32,m,n,k,locks,false,false,true
extern "C" int prepare24(){
    #define SET24(S,M,N,K) {cudaError_t rc=cudaFuncSetAttribute(BUILD24(S,M,N,K),cudaFuncAttributeMaxDynamicSharedMemorySize,49664);if(rc!=cudaSuccess)return int(rc);}
    SET24(2,0,4,8);SET24(2,5,8,4);SET24(4,0,4,8);SET24(4,5,8,4);
    #undef SET24
    return 0;
}
extern "C" int live24(const void*x,const void*w,const void*sc,void*y,void*tmp,int*locks,
        const int* sorted,const int*exp,const int*pad,const float*route,
        int m,int n,int k,int one,int mode,cudaStream_t stream){
    bool down=mode%10==1;
    if(!x||!w||!sc||!y||!tmp||!locks||!sorted||!exp||!pad||!route||one!=(down?1:6)||
        n!=(down?5120:640)||k!=(down?320:5120))return -1;
    if(down&&(m<12||m>48||m%6))return -2;
    if(!down&&(m<2||m>8))return -3;
    #define SELECT24(S) do{if(down){BUILD24(S,1,8,4)<<<384,128,32768,stream>>>(ARG24);} \
        else if(m==2){BUILD24(S,0,4,8)<<<256,128,49664,stream>>>(ARG24);} \
        else if(m==3){BUILD24(S,5,8,4)<<<256,128,49664,stream>>>(ARG24);} \
        else{BUILD24(S,5,8,4)<<<384,128,32768,stream>>>(ARG24);} }while(false)
    switch(mode){
        case 21:case 25:SELECT24(2);break;
        case 41:case 45:SELECT24(4);break;
        default:return -4;
    }
    #undef SELECT24
    return int(cudaPeekAtLastError());
}
