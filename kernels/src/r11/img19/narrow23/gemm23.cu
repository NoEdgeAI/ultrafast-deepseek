// Match the observed native short-route launch and split accounting.
// The 2-row variant uses 64 output columns x 128 inner dimension;
// the 3-row variant retains the 128 x 64 orientation and 256 CTAs.
#include "../../../engine/decode/short_marlin.cuh"
using namespace MARLIN_NAMESPACE_NAME;
#define BUILD23(M,N,K) ShortMarlin<M,1125899906909960l,562949953487106l,1125899906909960l,2814749767106568l,128,1,N,K,true,4,2,false>
extern "C" int prepare23(){
 #define SET23(M,N,K) {cudaError_t rc=cudaFuncSetAttribute(BUILD23(M,N,K),cudaFuncAttributeMaxDynamicSharedMemorySize,49664);if(rc!=cudaSuccess)return int(rc);}
 SET23(0,4,8);
 SET23(5,8,4);
 SET23(0,8,4);
 #undef SET23
 return 0;
}
extern "C" int first23(const void*x,const void*w,const void*sc,void*y,void*tmp,int*locks,
        const int* sorted,const int*exp,const int*pad,const float*route,
        int m,int n,int k,int one,int mode,cudaStream_t stream){
 if((m!=2&&m!=3)||n!=640||k!=5120||one!=6||!x||!w||!sc||!y||!tmp||!locks||!sorted||!exp||!pad)return -1;
 #define ARG23 (const int4*)x,(const int4*)w,(int4*)y,(int4*)tmp,nullptr,nullptr,(const int4*)sc,nullptr,nullptr,nullptr,sorted,exp,pad,route,one,false,k/32,m,n,k,locks,false,false,true
 if(m==2){BUILD23(0,4,8)<<<256,128,49664,stream>>>(ARG23);}
 else if(mode==0){BUILD23(0,8,4)<<<256,128,49664,stream>>>(ARG23);}
 else{BUILD23(5,8,4)<<<256,128,49664,stream>>>(ARG23);}
 #undef ARG23
 return int(cudaPeekAtLastError());
}

