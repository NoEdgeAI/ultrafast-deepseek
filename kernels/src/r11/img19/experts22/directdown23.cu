#include "directdown23.cuh"
#include <cuda_fp8.h>
using namespace MARLIN_NAMESPACE_NAME;
using bf=__nv_bfloat16;
#define SELECT(M) CompletePeer23<M,1,1125899906909960l,562949953487106l,1125899906909960l,2814749767106568l,128,1,8,4,true,4,2,false>
#define FIRE(M) case M: SELECT(M)<<<(m*40),128,32768,stream>>>(*packet,(const int4*)x,(const int4*)w,(int4*)y,(int4*)tmp,nullptr,nullptr,(const int4*)sc,nullptr,nullptr,nullptr,sorted,exp,pad,route,one,false,k/32,m,n,k,locks,false,false,true);break
extern "C" int directdown23(const void*x,const void*w,const void*sc,void*y,void*tmp,int*locks,
        const int* sorted,const int*exp,const int*pad,const float*route,
        int m,int n,int k,int one,int mode,cudaStream_t stream,const end22::Params*packet){
    if(!packet||m%6||m<24||packet->mode<0||packet->mode>4||!packet->error)return -4;
    if(packet->mode&&(!packet->side||!packet->local||!packet->arrivals||!packet->epochs))return -5;
    if(packet->mode>1&&(!packet->data||!packet->spill))return -6;
    if(packet->mode==4&&(packet->pad<0||packet->pad>7))return -7;
    bool down=true;
    if(m<=0||m>48||one!=(down?1:6)||n!=(down?5120:640)||k!=(down?320:5120))return -1;
    switch(mode){FIRE(1);FIRE(2);FIRE(4);FIRE(8);FIRE(40);default:return -2;}
    return int(cudaPeekAtLastError());
}
