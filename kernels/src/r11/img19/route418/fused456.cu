// Calls only for smooth TP8 captures using an unmodified ordered MXFP8
// output projection, with a private host region per verification width.
#include "combined.cuh"
#include "head456.cuh"
#include <stdint.h>
static_assert(sizeof(U)==8 && sizeof(WarmList)==136 && sizeof(ReadBook18)==40);
extern "C" int room456(){return int(sizeof(Region));}
extern "C" int forecast456(const __nv_bfloat16*x,const uint4*w,const unsigned char*sc,
       __nv_bfloat16*raw,U*result,Region*host,U*epochs,unsigned*issued,
       const WarmList*table,const ReadBook18*book,int rank,int m,int warm,cudaStream_t stream,int method,int thin,int count){
    if(!x||!w||!sc||!raw||!result||!host||!epochs||!issued||!table||!book)return -41;
    if(m<4||m>6||rank<0||rank>7||warm!=128)return -42;
    if(((uintptr_t(x)|uintptr_t(result)|uintptr_t(raw)|uintptr_t(epochs))&7u)||
       ((uintptr_t(w)|uintptr_t(sc))&15u)||(uintptr_t(issued)&3u)||
       (uintptr_t(host)&127u)||reinterpret_cast<void*>(raw)==reinterpret_cast<void*>(result))return -43;
    if(!valid18(*book)||book->count!=5||book->down!=5||!admissible(*table)||
         table->count-table->unused!=5||table->unused<0||table->unused>3)return -44;
    int sizes[5]={384*5120*2,5120*576,288*5120,5120*576/32,288*5120/32};
    for(int i=0;i<5;i++)if(table->span[i].bytes!=sizes[i])return -45;
    if((count!=128&&count!=160&&count!=192)||unsigned(thin)>1)return -46;
    at185::State a{epochs,issued,result,host,rank,164,700,1050,620,count};
    at151::State b{epochs,issued,result,host,rank,160,700,1050,620,count};
    #define A456(M,T) if(method==M && thin==T){ \
       if(m==4)at185::layer<8,1024,58,T,0,M><<<164+count,256,0,stream>>>(x,w,sc,raw,m,5120,a,*table,*book); \
       else at151::layer<8,1024,58,T,M><<<160+m+count,256,0,stream>>>(x,w,sc,raw,m,5120,b,*table,*book); \
       return int(cudaPeekAtLastError());}
    #define B456(M) A456(M,0) A456(M,1)
    B456(7) B456(6) B456(5) B456(1) B456(3) B456(4)
    #undef B456
    #undef A456
    return -47;
}
