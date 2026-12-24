
#include "stream28.cuh"
using namespace MARLIN_NAMESPACE_NAME;
#define CALL28(H,S,M,N,K) Stream28<H,2,M,1125899906909960l,562949953487106l,1125899906909960l,2814749767106568l,128,1,N,K,true,S,2,false>
#define ARG24 (const int4*)x,(const int4*)w,(int4*)y,(int4*)tmp,nullptr,nullptr,(const int4*)sc,nullptr,nullptr,nullptr,sorted,exp,pad,route,one,false,k/32,m,n,k,locks,false,false,true
extern "C" int setup28(){
    #define CHECK28(M,N,K,H,S) do {auto rc=cudaFuncSetAttribute(CALL28(H,S,M,N,K),cudaFuncAttributeMaxDynamicSharedMemorySize,49664);if(rc!=cudaSuccess)return int(rc);}while(0)
    CHECK28(0,4,8,0,2);CHECK28(5,8,4,0,2);
    CHECK28(0,4,8,1,2);CHECK28(5,8,4,1,2);
    CHECK28(0,4,8,2,2);CHECK28(5,8,4,2,2);
    CHECK28(0,4,8,3,2);CHECK28(5,8,4,3,2);
    CHECK28(0,4,8,4,2);CHECK28(5,8,4,4,2);
    CHECK28(0,4,8,0,3);CHECK28(5,8,4,0,3);
    CHECK28(0,4,8,1,3);CHECK28(5,8,4,1,3);
    CHECK28(0,4,8,2,3);CHECK28(5,8,4,2,3);
    CHECK28(0,4,8,3,3);CHECK28(5,8,4,3,3);
    CHECK28(0,4,8,4,3);CHECK28(5,8,4,4,3);
    CHECK28(0,4,8,0,4);CHECK28(5,8,4,0,4);
    CHECK28(0,4,8,1,4);CHECK28(5,8,4,1,4);
    CHECK28(0,4,8,2,4);CHECK28(5,8,4,2,4);
    CHECK28(0,4,8,3,4);CHECK28(5,8,4,3,4);
    CHECK28(0,4,8,4,4);CHECK28(5,8,4,4,4);
    CHECK28(0,4,8,0,5);CHECK28(5,8,4,0,5);
    CHECK28(0,4,8,1,5);CHECK28(5,8,4,1,5);
    CHECK28(0,4,8,2,5);CHECK28(5,8,4,2,5);
    CHECK28(0,4,8,3,5);CHECK28(5,8,4,3,5);
    CHECK28(0,4,8,4,5);CHECK28(5,8,4,4,5);
    return 0;
}
extern "C" int stage28(const void*x,const void*w,const void*sc,void*y,void*tmp,int*locks,
        const int* sorted,const int*exp,const int*pad,const float*route,
        int m,int n,int k,int one,int mode,cudaStream_t stream){
    bool down=mode%10==1;
    if(!x||!w||!sc||!y||!tmp||!locks||!sorted||!exp||!pad||!route||one!=(down?1:6)||
        n!=(down?5120:640)||k!=(down?320:5120))return -1;
    if(down&&(m<12||m>48||m%6))return -2;
    if(!down&&(m<2||m>8||mode%10!=5))return -3;
    #define SELECT28(H,S) do{if(down){CALL28(H,S,1,8,4)<<<384,128,32768,stream>>>(ARG24);} \
        else if(m==2){CALL28(H,S,0,4,8)<<<256,128,49664,stream>>>(ARG24);} \
        else if(m==3){CALL28(H,S,5,8,4)<<<256,128,49664,stream>>>(ARG24);} \
        else{CALL28(H,S,5,8,4)<<<384,128,32768,stream>>>(ARG24);} }while(false)
    switch(mode/10){
        case 20:SELECT28(0,2);break;
        case 21:SELECT28(1,2);break;
        case 22:SELECT28(2,2);break;
        case 23:SELECT28(3,2);break;
        case 24:SELECT28(4,2);break;
        case 30:SELECT28(0,3);break;
        case 31:SELECT28(1,3);break;
        case 32:SELECT28(2,3);break;
        case 33:SELECT28(3,3);break;
        case 34:SELECT28(4,3);break;
        case 40:SELECT28(0,4);break;
        case 41:SELECT28(1,4);break;
        case 42:SELECT28(2,4);break;
        case 43:SELECT28(3,4);break;
        case 44:SELECT28(4,4);break;
        case 50:SELECT28(0,5);break;
        case 51:SELECT28(1,5);break;
        case 52:SELECT28(2,5);break;
        case 53:SELECT28(3,5);break;
        case 54:SELECT28(4,5);break;
        default:return -4;
    }
    return int(cudaPeekAtLastError());
}
