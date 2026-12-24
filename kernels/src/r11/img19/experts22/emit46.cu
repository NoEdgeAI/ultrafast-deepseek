#include "emit46.cuh"
using namespace MARLIN_NAMESPACE_NAME;
#define BUILD24(S,M,N,K) Emit46<S,M,1125899906909960l,562949953487106l,1125899906909960l,2814749767106568l,128,1,N,K,true,4,2,false>
#define ARG24 (const int4*)x,(const int4*)w,(int4*)y,(int4*)tmp,nullptr,nullptr,(const int4*)sc,nullptr,nullptr,nullptr,sorted,exp,pad,route,one,false,k/32,m,n,k,locks,false,false,true

extern "C" int send46(const void*x,const void*w,const void*sc,void*y,void*tmp,int*locks,
        const int* sorted,const int*exp,const int*pad,const float*route,
        int m,int n,int k,int one,int mode,cudaStream_t stream){
    if(!x||!w||!sc||!y||!tmp||!locks||!sorted||!exp||!pad||!route||one!=6||n!=640||k!=5120
       ||m<4||m>8||mode!=25)return -1;
    BUILD24(2,5,8,4)<<<384,128,32768,stream>>>(ARG24);
    return int(cudaPeekAtLastError());
}
