// Differential oracle for ONE PE endpoint. Every remote input and response
// is preseeded, even when probing an alternating sequence or a spill.
// No CUDA device is reset, no IPC, shared model memory or service mappings.
#include "wave.h"
#include "read18.cuh"
#include "../experts22/finishmoe22.cuh"
#include <dlfcn.h>
#include <algorithm>
#include <memory>
#include <numeric>
#include <cassert>
#include <array>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <random>
using V=unsigned long long;
using BF=__nv_bfloat16;
using Call=int(*)(const unsigned*,const uint4*,const unsigned*,BF*,const int*,const int*,const int*,
                  int,int,int,int,int,int,int,cudaStream_t,const end22::Params*,Region*,const WarmList*,const int*,V*,int);
#define OK(v) do{if((int)(v)!=0){fprintf(stderr,"probe failed at %d\n",__LINE__);std::exit(20);}}while(0)
void* sym(const char*p,const char*s){
    void* h=dlopen(p,RTLD_NOW|RTLD_LOCAL);assert(h);
    void* f=dlsym(h,s);assert(f);return f;
}
static void cell(V*address,V*other,V val,V seq){
    V stamp=(((seq-1)%127)+1)<<56;
    V packet=stamp;
    bool unusual=false;
    for(int i=0;i<4;i++){
        unsigned n=val>>(16*i),e=(n>>7)&255u;
        unsigned y=e==0?63:e-96;
        if(y>63||e==159)unusual=true;
        packet|=V((n&127)|((n&32768)>>2)|((y&63)<<7))<<(14*i);
    }
    if(unusual){*other=(seq<<8)|(val>>56);packet=(1ull<<63)|stamp|(val&0x00ffffffffffffffull);}
    *address=packet;
}
V data(unsigned a){
    V out=0;
    for(int i=0;i<4;i++){
        a=1664525u*a+1013904223u;
        unsigned e=116u+((a>>22)%16);
        if(a%199==0)e=177;
        if(a%215==0)e=91;
        if(a%209==0)e=0;
        out|=V((a&32768u)|(e<<7)|(a&127u))<<(16*i);
    }
    return out;
}
template<typename T> T* alloc(size_t n){
    T* p=nullptr;OK(cudaMalloc(&p,n*sizeof(T)));OK(cudaMemset(p,0,n*sizeof(T)));return p;
}
template<typename T> void send(T*dev,const T*cpu,size_t n){OK(cudaMemcpy(dev,cpu,n*sizeof(T),cudaMemcpyHostToDevice));}
template<typename T> void take(T*cpu,const T*dev,size_t n){OK(cudaMemcpy(cpu,dev,n*sizeof(T),cudaMemcpyDeviceToHost));}

struct Result {
    alignas(4096) Region h[2];
    V raw[8*1280],output[8*1280],epochs[160];unsigned arr[40];
};
int main(int argc,char**argv){
    if(argc!=2||!std::getenv("P102_SHADOW539")||!std::getenv("CUDA_VISIBLE_DEVICES")||
       std::strcmp(std::getenv("CUDA_VISIBLE_DEVICES"),"3"))return 22;
    int n;OK(cudaGetDeviceCount(&n));assert(n==1);OK(cudaSetDevice(0));
    size_t bytes,total;OK(cudaMemGetInfo(&bytes,&total));assert(bytes>(4600ull<<20));
    bool brief=atoi(argv[1])!=0;
    using Older=int(*)(const void*,const void*,const void*,void*,void*,Region*,V*,unsigned*,const WarmList*,const ReadBook18*,int,int,int,cudaStream_t);
    using Trial=int(*)(const void*,const void*,const void*,void*,void*,Region*,V*,unsigned*,const WarmList*,const ReadBook18*,int,int,int,cudaStream_t,int,int,int);
    Older normal=(Older)sym("../latency22/libfused192.so","forecast176");
    Trial fast=(Trial)sym("./libfused539.so","forecast539");
    assert(((int(*)())sym("./libfused539.so","room539"))()==sizeof(Region));
    auto cap=(int(*)(int))sym("./libfused539.so","roomBlocks539");
    for(int m:{4,5,6}){int active=cap(m);printf("residency539 %d %d\n",m,active);assert(active>=384);}
    auto hold=alloc<unsigned char>(sizeof(Result)+4096);
    auto*r=reinterpret_cast<Result*>((uintptr_t(hold)+4095)&~uintptr_t(4095));
    auto a=std::make_unique<Result>(),base=std::make_unique<Result>(),out=std::make_unique<Result>();
    auto buffer=alloc<unsigned char>(24*1024*1024);
    auto token=alloc<int>(6);
    auto w=alloc<unsigned char>(5120*1024);
    auto sc=alloc<unsigned char>(5120*32);
    auto x=alloc<unsigned short>(8*1024);
    auto bad=alloc<unsigned>(1);
    std::mt19937 gen(127539);
    std::vector<unsigned char> weights(5120*1024),scales(5120*32);
    std::vector<unsigned short> activations(8*1024);
    for(auto&elem:activations)elem=(gen()&0x807fu)|((115+gen()%15)<<7);
    for(auto&elem:weights)elem=(gen()&0x80u)|(gen()%123);
    for(auto&elem:scales)elem=113+gen()%13;
    send(w,weights.data(),weights.size());send(sc,scales.data(),scales.size());send(x,activations.data(),activations.size());
    int ids[]={4,2,0,3,1,1};send(token,ids,6);
    WarmList span{};span.count=5;
    const int sz[]={384*5120*2,5120*576,288*5120,5120*576/32,288*5120/32};
    int offset=0;
    for(int j=0;j<5;j++){span.span[j]={buffer+offset,sz[j],0};offset+=sz[j];}
    assert(admissible(span)&&offset==8494080);
    ReadBook18 book{buffer+8494080,buffer+8494080+8192000,token,token+5,5,5};
    assert(valid18(book)&&8494080+8192000+5*819200<=24*1024*1024);
    cudaStream_t stream;OK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    long long values=0;int batches=0;
    for(int m:{4,5,6})for(int probe=0;probe<(brief?2:16);probe++){
        V seq=probe%4==0?1:probe%4==1?128:probe%4==2?127:((1ull<<32)+250);int rank=(probe+m)%8;
        std::memset(a.get(),0,sizeof(Result));
        std::fill_n(a->epochs,m,seq-1);
        a->arr[0]=160*(seq-1);
        std::memset(a->raw,0xa1,sizeof(a->raw));
        std::memset(a->output,0xb1,sizeof(a->output));
        for(int k=0;k<m*1280;k++)for(int q=0;q<9;q++){
            auto ptr=[&](int z){return (V*)(q<8?a->h[z].inputs[q]:a->h[z].output)+k;};
            cell(ptr(0),ptr(1),data(gen()),seq);
        }
        auto run=[&](int method,int thin,int count,Result*dest){
            send(r,a.get(),1);OK(cudaStreamSynchronize(nullptr));
            #define COMMON x,w,sc,r->raw,r->output,r->h,r->epochs,r->arr,&span,&book,rank,m,128,stream
            if(method<0)OK(normal(COMMON));
            else OK(fast(COMMON,method,thin,count));
            #undef COMMON
            OK(cudaStreamSynchronize(stream));take(dest,r,1);
            for(int j=0;j<m;j++)assert(dest->epochs[j]==seq);
            assert(dest->arr[0]==unsigned(160*seq));
            assert(!dest->h[0].fault[rank].v&&!dest->h[1].fault[rank].v);
        };
        run(-1,0,0,base.get());
        for(int mode:{40,80,120,160})for(int thin:{0,350,700})for(int count:{0,525,1050}){
            if(brief&&(thin!=(probe?700:0)||count!=(probe?1050:0)))continue;
            run(mode,thin,count,out.get());
            if(std::memcmp(base.get(),out.get(),sizeof(Result))){
                fprintf(stderr,"different output %d %d %d %d %d\n",m,rank,mode,thin,count);return 13;
            }
            batches++;values+=2*m*5120;
        }
    }
    OK(cudaStreamDestroy(stream));
    for(void*p:std::array<void*,7>{hold,buffer,token,w,sc,x,bad})OK(cudaFree(p));
    printf("compared539 %d %lld\n",batches,values);
}
