// Pinned SM89 single-device test on private synthetic buffers. Compare
// every byte, also inactive guard rows, and reuse the same epoch field.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <array>
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <dlfcn.h>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <random>
using U=unsigned;
struct Book{int*counts;int*order;const int*prior;const int*enabled;int decay;int amount;};
static_assert(sizeof(Book)==40);
using First=int(*)(const float*,float*,const float*,const float*,const void*,float*,void*,int,int,int,int,int,cudaStream_t);
using Last=int(*)(const int*,int*,int*,int*,const void*,void*,int,int,cudaStream_t,const Book*);
using Trial=int(*)(const float*,float*,const float*,const float*,const int*,float*,int*,int*,int*,int*,const uint4*,uint4*,const Book*,U*,int,int,int,cudaStream_t);
#define CHECK(call) do{int zzz=int(call);if(zzz){std::fprintf(stderr,"status %d line %d\n",zzz,__LINE__);std::exit(89);}}while(0)
struct Inputs{
    float partial[8*6144],bias[384],alt[384];int tokens[8],prior[384],on;
    alignas(16) uint4 acts[8*640];
};
struct Outputs{
    float scores[8*384],weight[8*6];int route[8*6],ids[8*6*8],experts[8*6],count;
    alignas(16) uint4 quant[8*640];
    int visits[384],rank[8];U arrival;
};
template<class T>T* storage(){
    T* data=nullptr;CHECK(cudaMalloc(&data,sizeof(T)));return data;
}
template<class T>T lib(const char*file,const char*fn){
    void*handle=dlopen(file,RTLD_NOW|RTLD_LOCAL);assert(handle);
    auto key=reinterpret_cast<T>(dlsym(handle,fn));assert(key);return key;
}
int main(int argc,char**argv){
    if(!std::getenv("P102_ROUTE489")||!std::getenv("CUDA_VISIBLE_DEVICES")||std::strcmp(std::getenv("CUDA_VISIBLE_DEVICES"),"3"))return 51;
    int cards=0;CHECK(cudaGetDeviceCount(&cards));assert(cards==1);
    CHECK(cudaSetDevice(0));
    size_t free0,total;CHECK(cudaMemGetInfo(&free0,&total));assert(free0>3500ull<<20);
    const bool fast=argc==2&&std::strcmp(argv[1],"small")==0;
    auto select=lib<First>("./liborder446.so","choose446");
    auto arrange=lib<Last>("../../../vr18k5_pipe469/vllm_sm80/distributed/libhistory26.so","top26");
    auto new_api=lib<Trial>("./libcohort489.so","finish489");
    cudaStream_t s;CHECK(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    Inputs h={};Outputs first{},last{},control{};
    auto in=storage<Inputs>();auto y=storage<Outputs>();auto r=storage<Outputs>();
    std::mt19937 gen(71858289);
    auto ran=[&]()->float{return float(int(gen()%4096)-2048)/512.f;};
    int loops=0;uint64_t size=0;
    for(int it=0;it<(fast?2:80);it++)for(int m=4;m<=8;m++){
        if(fast&&m!=4&&m!=8)continue;
        int tag=it%8;
        const int anchor=129264;
        h.on=it%5?1:0;
        for(int j=0;j<8;j++)h.tokens[j]=anchor+j-1;
        for(int j=0;j<384;j++){
            h.bias[j]=tag==0?0.f:ran()*.1f;
            h.alt[j]=tag<2?0.f:ran()*.2f;
            h.prior[j]=tag==0?0:int(gen()%96);
        }
        for(int row=0;row<8;row++)for(int j=0;j<6144;j++){
            float v=ran();
            if(tag==0)v=0.;
            if(tag==1)v=1.e-7f*(j%2?-1.f:1.f);
            if(tag==2)v=((j%384)/6==row)?24.f:-16.f;
            if(tag==3)v=j%2?1.e5f:-1.e5f;
            if(tag==4)v=(j%384)<3?8.f:0.f;
            if(tag==5)v=(j%384)>377?10.f:-10.f;
            h.partial[row*6144+j]=v;
        }
        for(int j=0;j<8*640;j++){
            unsigned short values[8];
            for(int k=0;k<8;k++){
                U sign=gen()&32768u;
                U expo=tag==0?0:tag==1?105:tag==2?130:97+gen()%36;
                values[k]=static_cast<unsigned short>(sign|(expo<<7)|(gen()&127u));
            }
            std::memcpy(h.acts+j,values,16);
        }
        std::memset(&control,0xcf,sizeof(control));
        control.arrival=0;
        for(int j=0;j<384;j++)control.visits[j]=int(gen()%120);
        for(int j=0;j<8;j++)control.rank[j]=383-j;
        CHECK(cudaMemcpyAsync(in,&h,sizeof(h),cudaMemcpyHostToDevice,s));
        const float*alt=it%3!=0?in->alt:nullptr;
        const int*tok=alt?in->tokens:nullptr;
        const int decay=tag%3==0?0:tag%3==1?2:3;
        const int amount=(it%4==3?96:3);
        Book mainBook{y->visits,y->rank,in->prior,&in->on,decay,amount};
        Book nextBook{r->visits,r->rank,in->prior,&in->on,decay,amount};
        for(int k=0;k<12;k++){
            CHECK(cudaMemcpyAsync(y,&control,sizeof(control),cudaMemcpyHostToDevice,s));
            CHECK(cudaMemcpyAsync(r,&control,sizeof(control),cudaMemcpyHostToDevice,s));
            for(int pass=0;pass<(fast?1:3);pass++){
                CHECK(select(in->partial,y->scores,in->bias,alt,tok,y->weight,y->route,m,anchor,32,3,1,s));
                CHECK(arrange(y->route,y->ids,y->experts,&y->count,in->acts,y->quant,m,256,s,&mainBook));
                CHECK(new_api(in->partial,r->scores,in->bias,alt,tok,r->weight,r->route,r->ids,r->experts,&r->count,
                              in->acts,r->quant,&nextBook,&r->arrival,m,anchor,k,s));
                CHECK(cudaMemcpyAsync(&first,y,sizeof(first),cudaMemcpyDeviceToHost,s));
                CHECK(cudaMemcpyAsync(&last,r,sizeof(last),cudaMemcpyDeviceToHost,s));
                CHECK(cudaStreamSynchronize(s));
                if(std::memcmp(&first,&last,sizeof(last))){
                    int offset=0;
                    while(reinterpret_cast<unsigned char*>(&first)[offset]==reinterpret_cast<unsigned char*>(&last)[offset])offset++;
                    std::fprintf(stderr,"difference %d %d %d %d %d\n",it,m,k,pass,offset);
                    return 96;
                }
                assert(first.count%8==0&&first.count>=48&&first.count<=m*48&&last.arrival==0);
                loops++;size+=sizeof(last);
            }
        }
    }
    CHECK(cudaFree(y));CHECK(cudaFree(r));CHECK(cudaFree(in));CHECK(cudaStreamDestroy(s));
    std::printf("checked489 %d %llu\n",loops,(unsigned long long)size);
}
