// Calls only for smooth TP8 captures using an unmodified ordered MXFP8
// output projection, with a private host region per verification width.
#include "combined.cuh"
#include "gem151.cuh"
#include "select185.cuh"
#include <stdint.h>
static_assert(sizeof(U)==8 && sizeof(WarmList)==136 && sizeof(ReadBook18)==40);
extern "C" int room176(){return int(sizeof(Region));}
extern "C" int forecast176(const __nv_bfloat16*x,const uint4*w,const unsigned char*sc,
       __nv_bfloat16*raw,U*result,Region*host,U*epochs,unsigned*issued,
       const WarmList*table,const ReadBook18*book,int rank,int m,int warm,cudaStream_t stream){
    if(!x||!w||!sc||!raw||!result||!host||!epochs||!issued||!table||!book)return -41;
    if(m<4||m>6||rank<0||rank>7||warm!=128)return -42;
    if(((uintptr_t(x)|uintptr_t(result)|uintptr_t(raw)|uintptr_t(epochs))&7u)||
       ((uintptr_t(w)|uintptr_t(sc))&15u)||(uintptr_t(issued)&3u)||
       (uintptr_t(host)&127u)||reinterpret_cast<void*>(raw)==reinterpret_cast<void*>(result))return -43;
    if(!valid18(*book)||book->count!=5||book->down!=5||!admissible(*table)||
         table->count-table->unused!=5||table->unused<0||table->unused>3)return -44;
    int sizes[5]={384*5120*2,5120*576,288*5120,5120*576/32,288*5120/32};
    for(int i=0;i<5;i++)if(table->span[i].bytes!=sizes[i])return -45;
    if(m==4){
        at185::State cfg{epochs,issued,result,host,rank,164,700,1050,620,160};
        at185::layer<8,1024,58,1,0><<<160+4+160,256,0,stream>>>(x,w,sc,raw,m,5120,cfg,*table,*book);
        return int(cudaPeekAtLastError());
    }
    at151::State cfg{epochs,issued,result,host,rank,160,700,1050,620,warm};
    at151::layer<8,1024,58><<<160+m+warm,256,0,stream>>>(x,w,sc,raw,m,5120,cfg,*table,*book);
    return int(cudaPeekAtLastError());
}
