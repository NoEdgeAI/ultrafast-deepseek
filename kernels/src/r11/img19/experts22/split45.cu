#include "split45.cuh"
#include <cuda_bf16.h>
using namespace MARLIN_NAMESPACE_NAME;
#define BUILD24(T,S,M,N,K) Split45<T,S,M,1125899906909960l,562949953487106l,1125899906909960l,2814749767106568l,128,1,N,K,true,4,2,false>
#define ARG24 (const int4*)x,(const int4*)w,(int4*)y,(int4*)tmp,nullptr,nullptr,(const int4*)sc,nullptr,nullptr,nullptr,sorted,exp,pad,route,one,false,k/32,m,n,k,locks,false,false,true

template<int FORM,bool SPEC>
__device__ __forceinline__ void fold45(int z,int seg,int idx,int row,int lane,int j,const int*sort,int m,const void*buffer,__nv_bfloat16* dst){
    const int target=sort[(z/5)*8+row];
    if((unsigned)target>=(unsigned)(6*m))return;
    const int start=z*80/seg;
    const int count=(z*80+79)/seg+1-start;
    float a,b;
    #pragma unroll 1
    for(int p=0;p<(SPEC?13:count);p++){
        if(SPEC&&p>=count)break;
        const int base=z+start+p;
        float2 v;
        if constexpr(FORM==1){
            const float4* src=reinterpret_cast<const float4*>(buffer);
            float4 val=src[base*256+(row>>1)*64+idx];
            v=row&1?make_float2(val.y,val.w):make_float2(val.x,val.z);
        }else{
            const float2* src=reinterpret_cast<const float2*>(buffer);
            constexpr int pitch=FORM==2?128:64;
            v=src[base*pitch*8+row*pitch+idx];
        }
        if(p==0){a=v.x;b=v.y;}
        else{a=__fadd_rn(v.x,a);b=__fadd_rn(v.y,b);}
    }
    int dest=target*640+(z%5)*128+(lane/8)*64+j*16+(lane%8);
    dst[dest]=__float2bfloat16_rn(a);dst[dest+8]=__float2bfloat16_rn(b);
}
template<int FORM,int LAYOUT>
__global__ void output45(const int* __restrict__ sort,const int* __restrict__ pad,int m,const void* __restrict__ buffer,__nv_bfloat16* __restrict__ dst){
    const int e=*pad/8;const int step=(e*400+383)/384;
    int z=blockIdx.x;
    if constexpr(LAYOUT==1 || LAYOUT==3) z>>=1;
    if(z>=e*5)return;
    int idx=threadIdx.x%64;int lane=idx%16,j=idx/16;
    if constexpr(LAYOUT==1 || LAYOUT==3){
        int row=(blockIdx.x&1)+2*(threadIdx.x/64);
        fold45<FORM,LAYOUT==3>(z,step,idx,row,lane,j,sort,m,buffer,dst);
    }else if constexpr(LAYOUT==2){
        int row=threadIdx.x/64;
        fold45<FORM,false>(z,step,idx,row,lane,j,sort,m,buffer,dst);
    }else{
        for(int row=threadIdx.x/64;row<8;row+=2){
            if((unsigned)sort[(z/5)*8+row]>=(unsigned)(m*6))break;
            fold45<FORM,false>(z,step,idx,row,lane,j,sort,m,buffer,dst);
        }
    }
}
extern "C" int setup45(){return 0;}
extern "C" int split45(const void*x,const void*w,const void*sc,void*y,void*tmp,int*locks,
        const int* sorted,const int*exp,const int*pad,const float*route,
        int m,int n,int k,int one,int mode,cudaStream_t stream){
    if(!x||!w||!sc||!y||!tmp||!locks||!sorted||!exp||!pad||!route||one!=6||n!=640||k!=5120
       ||m<4||m>8||mode%10!=5||mode<15||mode>125)return -1;
    #define SIDE45(T,L) output45<T,L><<<m*30*((L==3||L==1)?2:1),L==0?128:L==2?512:256,0,stream>>>(sorted,pad,m,tmp,(__nv_bfloat16*)y)
    #define PAIR45(T) case T: BUILD24(T,2,5,8,4)<<<384,128,32768,stream>>>(ARG24); switch((mode/10-1)/3){case 0:SIDE45(T,0);break;case 1:SIDE45(T,1);break;case 2:SIDE45(T,2);break;case 3:SIDE45(T,3);break;} break;
    switch((mode/10-1)%3+1){PAIR45(1);PAIR45(2);PAIR45(3);}
    return int(cudaPeekAtLastError());
}
