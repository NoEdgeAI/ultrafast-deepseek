#include "ten.cuh"
namespace ten{
template<int N,int K>
int launch(const Vec*x,const Vec*s,Vec*y,Region*h,unsigned*q,int rank,int size,
           cudaStream_t stream,Plan p,int format){
    #define SEND(I,O) exchange<N,K,I,O><<<p.send,p.threads,0,stream>>>(x,s,y,h,q,rank,size,p.tuning,p.recv,p.algorithm)
    switch(format){
        case 0:SEND(false,false);break;
        case 1:SEND(true,false);break;
        case 2:SEND(false,true);break;
        case 3:SEND(true,true);break;
        default:return -81;
    }
    #undef SEND
    return int(cudaPeekAtLastError());
}
__global__ void packing(const Vec*first,const u*pair,Vec*out,u*tail,Vec*packet,uint2*aux,u*code,int n){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    Vec p=pack({first[i],pair[i]},aux,i);
    packet[i]=p;
    Pair res=unpack(p,aux,i);
    out[i]=res.first;tail[i]=res.last;code[i]=p.w>>24;
}
}
extern "C" int ten16(const Vec*x,const Vec*s,Vec*y,Region*h,unsigned*q,int rank,int size,cudaStream_t stream,Plan p,int k,int format){
    if(p.nr!=2&&p.nr!=8)return -70;
    if(!x||!y||!h||!q||size<40960||size>81920||size%10240||size/20*24>WIDTH||p.nw!=0||rank<0||rank>=p.nr||
       p.send<2||p.send>16||p.threads<64||p.threads>1024||p.tuning<1||p.tuning>2||
       (p.algorithm!=41&&p.algorithm!=44)||p.recv<=0||p.recv>11000)return -71;
    #define ACT(N,K) ten::launch<N,K>(x,s,y,h,q,rank,size,stream,p,format)
    if(k==0)return p.nr==2?ACT(2,0):ACT(8,0);
    if(k==6&&s)return p.nr==2?ACT(2,6):ACT(8,6);
    return -74;
}
extern "C" int roundtrip(const Vec*a,const unsigned*b,Vec*ao,unsigned*bo,Vec*buf,uint2*aux,unsigned*tag,int groups,cudaStream_t st){
    if(groups<1||groups>2097152||!a||!b||!ao||!bo||!buf||!aux||!tag)return -75;
    ten::packing<<<(groups+255)/256,256,0,st>>>(a,b,ao,bo,buf,aux,tag,groups);
    return int(cudaPeekAtLastError());
}
