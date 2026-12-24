// Single-device upper-projection differential test, independent of vLLM.
// All inputs, graph state, outputs and stress records are privately allocated.
#include <cuda_runtime.h>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <random>
#include <numeric>
#include <vector>
#include <dlfcn.h>
using U=unsigned;
using Fn=int(*)(const U*,const uint4*,const U*,float*,const int*,const int*,const int*,int,int,int,int,cudaStream_t);
#define OK(call) do{if(int(call)){fprintf(stderr,"failure line %d\n",__LINE__);return 41;}}while(0)
Fn get(const char*file,const char*name){
    void* lib=dlopen(file,RTLD_NOW|RTLD_LOCAL);
    assert(lib);
    auto sym=dlsym(lib,name);assert(sym);return reinterpret_cast<Fn>(sym);
}
template<class T>T* make(std::vector<T>const&v){
    T*p=nullptr;
    assert(cudaMalloc(&p,v.size()*sizeof(T))==cudaSuccess);
    assert(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice)==cudaSuccess);
    return p;
}
int main(int argc,char**argv){
    if(argc!=2||!std::getenv("P102_UP537")||!std::getenv("CUDA_VISIBLE_DEVICES")||
       std::strcmp(std::getenv("CUDA_VISIBLE_DEVICES"),"3")!=0)return 22;
    bool tiny=std::strcmp(argv[1],"short")==0;
    assert(tiny||std::strcmp(argv[1],"full")==0);
    int devices=0;OK(cudaGetDeviceCount(&devices));assert(devices==1);
    OK(cudaSetDevice(0));
    size_t total,free;OK(cudaMemGetInfo(&free,&total));
    assert(total>47ull<<30 && free>4730ull<<20);
    auto old=get("../route80/libdirect105.so","up105");
    auto probe=get("./liblane537.so","up537");
    std::mt19937 rng(530711+int(tiny));
    std::vector<U>x(8*2560),w(48*409600),meta(48*12800);
    for(auto&v:x){
        U a=0x3c00u+(rng()%1300u),b=0x3b00u+(rng()%1450u);
        v=(a|(b<<16))|(rng()&0x80008000u);
        if(rng()%23==0)v&=0xffff0000u;
    }
    for(auto&v:w)v=rng();
    for(auto&v:meta)v=rng();
    std::vector<int>slot(384+48+1,0);
    constexpr int cells=400240;
    std::vector<U>expected(cells),actual(cells);
    U*dx=make(x);U*dw=make(w);U*dm=make(meta);
    U*out=make(actual);int*order=make(slot);
    cudaStream_t stream;
    OK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    uint64_t trials=0,checks=0;int shapes=0;
    for(int m=4;m<=8;m++)for(int n=6;n<=6*m;n++){
        if(tiny&&!((m==4&&n==6)||(m==8&&n==47)))continue;
        shapes++;
        std::fill(slot.begin(),slot.end(),6*m);
        std::iota(slot.begin()+384,slot.begin()+432,0);
        std::shuffle(slot.begin()+384,slot.begin()+432,rng);
        slot[432]=n*8;
        for(int i=0;i<6*m;i++){
            int off=(i%n)*8+i/n;
            assert(off>=0&&off<384&&slot[off]==6*m);
            slot[off]=i;
        }
        for(int j=0;j<n;j++)std::shuffle(slot.begin()+j*8,slot.begin()+(j+1)*8,rng);
        OK(cudaMemcpyAsync(order,slot.data(),sizeof(int)*slot.size(),cudaMemcpyHostToDevice,stream));
        for(int i=-1;i<24;i++){
            OK(cudaMemsetAsync(out,0xff,cells*sizeof(U),stream));
            Fn f=i<0?old:probe;
            OK(f(dx,(const uint4*)dw,dm,(float*)out,order,order+384,order+432,m,i<0?1:i,2,2,stream));
            OK(cudaMemcpyAsync(actual.data(),out,cells*sizeof(U),cudaMemcpyDeviceToHost,stream));
            OK(cudaStreamSynchronize(stream));
            if(i<0){
                expected=actual;
                for(int j=0;j<m*30;j++){
                    float count;std::memcpy(&count,&actual[400000+j],sizeof(float));
                    assert(count>=1&&count<=13);
                }
                continue;
            }
            if(expected!=actual){fprintf(stderr,"mismatch in %d %d %d\n",m,n,i);return 14;}
            checks+=cells;trials++;
        }
    }
    OK(cudaStreamDestroy(stream));OK(cudaFree(dx));OK(cudaFree(dw));OK(cudaFree(dm));OK(cudaFree(out));OK(cudaFree(order));
    printf("compared537 %d %llu %llu\n",shapes,(unsigned long long)trials,(unsigned long long)checks);
    return 0;
}
