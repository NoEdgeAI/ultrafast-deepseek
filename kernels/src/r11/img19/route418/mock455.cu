// Differential oracle for ONE PE endpoint. Every remote input and response
// is preseeded, even when probing an alternating sequence or a spill.
// No CUDA device is reset, no IPC, shared model memory or service mappings.
#include "wave.h"
#include "read.cuh"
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
struct Result{
    alignas(4096) Region host[2];
    V raw[48*1280],local[8*1280],gen[48];
    unsigned ready[41];
};
struct Values{
    V* x=alloc<V>(48*80);
    uint4*w=alloc<uint4>(48*51200);
    unsigned*s=alloc<unsigned>(48*6400);
    int*slot=alloc<int>(440);
    V*shared=alloc<V>(8*1280);
    unsigned char*rawdst=alloc<unsigned char>(sizeof(Result)+4096);
    Result*work=(Result*)(((uintptr_t)rawdst+4095)&~uintptr_t(4095));
    ~Values(){for(void*p:std::array<void*,6>{x,w,s,slot,shared,rawdst})OK(cudaFree(p));}
};
int main(int argc,char**argv){
    if(argc!=2||!std::getenv("P102_SHADOW455")||!std::getenv("CUDA_VISIBLE_DEVICES")||
        std::strcmp(std::getenv("CUDA_VISIBLE_DEVICES"),"3")!=0)return 11;
    int n;OK(cudaGetDeviceCount(&n));assert(n==1);OK(cudaSetDevice(0));
    size_t bytes,total;OK(cudaMemGetInfo(&bytes,&total));assert(bytes>(4600ull<<20));
    int short_run=std::atoi(argv[1]);assert(short_run==0||short_run==1);
    Call base=(Call)sym("../latency22/libdirect193.so","send193");
    Call wide=(Call)sym("../latency22/libdirect201.so","send201");
    Call trial=(Call)sym("./libdirect455.so","send455");
    auto cap=(int(*)(int))sym("./libdirect455.so","residency455");
    auto size=(int(*)())sym("./libdirect455.so","size455");assert(size()==sizeof(Region));
    std::array<int,6> modes={1,3,4,5,6,7};
    for(int i:modes)assert(cap(i)>=384);
    auto inputs=std::make_unique<Result>(),expected=std::make_unique<Result>(),output=std::make_unique<Result>();
    Values dev;Result*d=dev.work;
    cudaStream_t stream;OK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    WarmList list{};list.count=5;list.unused=1;
    size_t offset=0;
    const int sizes[]={5120*1792,1280*4096,5120*1792/32,1280*4096/32,1024*4096};
    for(int j=0;j<5;j++){
       list.span[j]={(const unsigned char*)dev.w+offset,sizes[j],0};
       offset+=sizes[j];
    }
    assert(offset<48*819200u&&admissible(list));
    std::mt19937 gen(273448);
    // Includes nonuniform expert weights, full padded max shapes and scales.
    std::vector<uint4> w(48*51200);
    for(auto&v:w)v=make_uint4(gen(),gen(),gen(),gen());
    send(dev.w,w.data(),w.size());
    std::vector<unsigned>s(48*6400);for(auto&v:s)v=gen();
    send(dev.s,s.data(),s.size());
    std::vector<V>x(48*80),side(8*1280);
    for(auto&v:x)v=(data(gen())&0x807f807f807f807full)|0x3e003f003e803d80ull;
    for(auto&v:side)v=data(gen());
    send(dev.x,x.data(),x.size());send(dev.shared,side.data(),side.size());
    V checked=0,cases=0,originals=0;
    for(int m:{4,5,6,8})for(int probe=0;probe<(short_run?2:32);probe++){
        int num=(probe%4==0)?6:(probe%4==1)?6*m:6+(gen()%(6*m-5));
        int rank=(probe*5+m)%8,owner=m==8?4:5;
        int grouping=1<<((probe+m)%3);
        std::array<V,7> epochs={{1,32,33,126,127,128,129}};
        V seq=epochs[(probe+m)%epochs.size()];
        int slot[440]={};std::fill_n(slot,384,6*m);
        int schedule[48],counts[48]={};
        std::iota(schedule,schedule+48,0);
        std::shuffle(schedule,schedule+num,gen);
        for(int i=0;i<6*m;i++){
            int t=schedule[i%num];assert(counts[t]<8);
            slot[8*t+(counts[t]++)]=i;
        }
        for(int i=0;i<num;i++)slot[384+i]=i;
        slot[432]=num*8;slot[433]=probe%2?3:7;
        send(dev.slot,slot,440);
        std::memset(inputs.get(),0,sizeof(Result));
        std::fill_n(inputs->gen,48,seq-1);
        std::memset(inputs->raw,0xcc,sizeof(inputs->raw));
        std::memset(inputs->local,0xee,sizeof(inputs->local));
        Region*b=inputs->host;
        for(int k=0;k<m*1280;k++)for(int r=0;r<9;r++){
            auto address=[&](int j){return (V*)(r==8?b[j].output:b[j].inputs[r])+k;};
            cell(address(0),address(1),data(gen()),seq);
        }
        auto run=[&](Call impl,int mode,Result*out){
            // Pageable source copies on the legacy stream have no implicit
            // order with a nonblocking replay stream. Finish fixture writes
            // before either endpoint is allowed to publish its first word.
            send(d,inputs.get(),1);
            OK(cudaStreamSynchronize(nullptr));
            end22::Params h{dev.shared,d->local,d->ready,d->gen,(V*)d->host[0].inputs[rank],(V*)d->host[1].inputs[rank],d->ready+40,2,0};
            OK(impl((unsigned*)dev.x,dev.w,dev.s,(BF*)d->raw,dev.slot,dev.slot+384,dev.slot+432,m,grouping,owner,
                    0,probe%4,probe%3==0?128:probe%3==1?192:256,rank,stream,&h,d->host,&list,dev.slot+433,d->gen+40,mode));
            OK(cudaStreamSynchronize(stream));take(out,d,1);
            for(int i=0;i<41;i++)if(out->ready[i]){
                fprintf(stderr,"unexpected counter m=%d probe=%d native=%d mode=%d i=%d value=%08x seq=%llu\n",m,probe,int(impl!=trial),mode,i,out->ready[i],seq);std::exit(27);
            }
            for(int i=0;i<40+(m==6?6:8);i++)if(out->gen[i]!=seq){
                fprintf(stderr,"unexpected epoch m=%d probe=%d native=%d mode=%d i=%d value=%llu seq=%llu\n",m,probe,int(impl!=trial),mode,i,out->gen[i],seq);std::exit(28);
            }
            assert(!out->host[0].fault[rank].v&&!out->host[1].fault[rank].v);
        };
        run(m==8?wide:base,1,expected.get());originals++;
        for(int mode:modes){
            if(short_run && probe!=int((mode>=5)))continue;
            run(trial,mode,output.get());
            if(std::memcmp(expected.get(),output.get(),sizeof(Result))){
                fprintf(stderr,"difference %d %d %d %d\n",m,probe,rank,mode);return 31;
            }
            checked+=m*5120*7;cases++;
        }
    }
    OK(cudaStreamDestroy(stream));
    printf("matches %llu %llu %llu\n",cases,originals,checked);
}
