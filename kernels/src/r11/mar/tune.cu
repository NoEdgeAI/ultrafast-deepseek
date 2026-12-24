/* Experiments using the unchanged vLLM Marlin microkernel and MXFP4 layout.
   We vary only the number of async stages. Preserve the stripe division,
   the number of threads per CTA and the full FP32 reduction order. */
#include "short_marlin.cuh"
using namespace MARLIN_NAMESPACE_NAME;
#define KERN(M,S) ShortMarlin<M,1125899906909960l,562949953487106l,1125899906909960l,2814749767106568l,128,1,8,4,true,S,2,false>
#define FIRE(M,S) case (M)*10+(S): KERN(M,S)<<<384,128,32768,stream>>>((const int4*)x,(const int4*)w,(int4*)y,(int4*)tmp,nullptr,nullptr,(const int4*)sc,nullptr,nullptr,nullptr,sorted,exp,pad,route,one,false,k/32,m,n,k,locks,false,false,true);break
#define OPTIONS(M) FIRE(M,2);FIRE(M,3);FIRE(M,4);FIRE(M,5);FIRE(M,6)
extern "C" int gemm(const void*x,const void*w,const void*sc,void*y,void*tmp,int*locks,
        const int* sorted,const int*exp,const int*pad,const float*route,
        int m,int n,int k,int one,int mode,cudaStream_t stream){
    const bool down=mode/10==1;
    if(m<=0||m>(down?48:8)||one!=(down?1:6)||n!=(down?5120:640)||k!=(down?320:5120))return -1;
    if(!(x&&w&&sc&&y&&tmp&&locks&&sorted&&exp&&pad&&route))return -2;
    switch(mode){OPTIONS(1);OPTIONS(5);default:return -3;}
    return int(cudaPeekAtLastError());
}
