#include "scale24.cuh"
#include <cuda_fp8.h>
using namespace MARLIN_NAMESPACE_NAME;
using bf=__nv_bfloat16;
#define SELECT(S,M) ShortScale24<S,M,1125899906909960l,562949953487106l,1125899906909960l,2814749767106568l,128,1,8,4,true,4,2,false>
#define FIRE(S,M) case (10*S+M): SELECT(S,M)<<<384,128,32768,stream>>>((const int4*)x,(const int4*)w,(int4*)y,(int4*)tmp,nullptr,nullptr,(const int4*)sc,nullptr,nullptr,nullptr,sorted,exp,pad,route,one,false,k/32,m,n,k,locks,false,false,true);break
extern "C" int scale24(const void*x,const void*w,const void*sc,void*y,void*tmp,int*locks,
        const int* sorted,const int*exp,const int*pad,const float*route,
        int m,int n,int k,int one,int mode,cudaStream_t stream){
    bool down=mode%10==1;
    if(m<=0||m>48||one!=(down?1:6)||n!=(down?5120:640)||k!=(down?320:5120))return -1;
    switch(mode){FIRE(0,1);FIRE(0,5);FIRE(1,1);FIRE(1,5);FIRE(2,1);FIRE(2,5);FIRE(3,1);FIRE(3,5);FIRE(4,1);FIRE(4,5);default:return -2;}
    return int(cudaPeekAtLastError());
}
