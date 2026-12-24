// One-device bounds proof for every read hint against exact allocation sizes.
// Inputs are synthetic. The kernels have no model or host output parameters.
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <algorithm>
#include <array>
using C=unsigned char;
using Fn=int(*)(const C*,const C*,const C*,const C*,const int*,const int*,const int*,int,int,int,cudaStream_t);
#define CHECK450(expr) do{if((int)(expr)){fprintf(stderr,"error at %d\n",__LINE__);std::exit(11);}}while(0)
__global__ void compare(const unsigned*data,unsigned expected,int len,unsigned*bad){
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<len;i+=gridDim.x*blockDim.x)
        if(data[i]!=expected)atomicAdd(bad,1u);
}
int main(){
    if(!getenv("P102_SAFETY450")||!getenv("CUDA_VISIBLE_DEVICES")||strcmp(getenv("CUDA_VISIBLE_DEVICES"),"3")!=0)return 10;
    int n=0;CHECK450(cudaGetDeviceCount(&n));assert(n==1);
    CHECK450(cudaSetDevice(0));
    size_t free,total;CHECK450(cudaMemGetInfo(&free,&total));assert(free>(4600ull<<20));
    const int bytes[4]={384*1638400,384*819200,384*51200,384*25600};
    void* handle=dlopen("./libread450.so",RTLD_NOW|RTLD_LOCAL);assert(handle);
    Fn run=reinterpret_cast<Fn>(dlsym(handle,"serve450"));assert(run);
    cudaStream_t q;CHECK450(cudaStreamCreateWithFlags(&q,cudaStreamNonBlocking));
    C*src[4];int*order,*mode,*flag;unsigned*bad;
    CHECK450(cudaMalloc(&order,16*4));CHECK450(cudaMalloc(&mode,4));CHECK450(cudaMalloc(&flag,4));
    CHECK450(cudaMalloc(&bad,4));CHECK450(cudaMemsetAsync(bad,0,4,q));
    long long sum=0;
    for(int k=0;k<4;k++){
        CHECK450(cudaMalloc(src+k,bytes[k]));
        assert((uintptr_t(src[k])&127u)==0);
        CHECK450(cudaMemsetAsync(src[k],k+71,bytes[k],q));sum+=bytes[k];
    }
    CHECK450(cudaStreamSynchronize(q));int launches=0;
    for(int i=0;i<5;i++){
        std::array<int,16>ids{};
        int enabled=i==4?0:1;
        for(int j=0;j<16;j++)ids[j]=i==0?383-j:i==1?j:i==2?(j%2?-1:384):i==3?(j%2?383:0):400+j;
        CHECK450(cudaMemcpyAsync(order,ids.data(),64,cudaMemcpyHostToDevice,q));
        CHECK450(cudaMemcpyAsync(flag,&enabled,4,cudaMemcpyHostToDevice,q));
        CHECK450(cudaStreamSynchronize(q));
        for(int profile=-1;profile<=37;profile++){
            CHECK450(cudaMemcpyAsync(mode,&profile,4,cudaMemcpyHostToDevice,q));
            for(int launch:{0,1}){
                CHECK450(run(src[0],src[1],src[2],src[3],order,flag,mode,launch,4,48,q));
                launches++;
            }
            CHECK450(cudaStreamSynchronize(q));
        }
        std::array<int,16>after{};int check[2]={};
        CHECK450(cudaMemcpy(after.data(),order,64,cudaMemcpyDeviceToHost));assert(after==ids);
        CHECK450(cudaMemcpy(check,flag,4,cudaMemcpyDeviceToHost));CHECK450(cudaMemcpy(check+1,mode,4,cudaMemcpyDeviceToHost));
        assert(check[0]==enabled && check[1]==37);
    }
    assert(run(src[0],src[1],src[2],src[3],order,flag,mode,2,4,48,q)==-7);
    assert(run(src[0],src[1],src[2],src[3],order,flag,mode,1,6,48,q)==-7);
    assert(run(src[0],src[1],src[2],src[3],order,flag,mode,1,4,51,q)==-7);
    assert(run(src[0],src[1],src[2],src[3],order,flag,nullptr,1,4,48,q)==-7);
    assert(run(src[0]+1,src[1],src[2],src[3],order,flag,mode,1,4,48,q)==-7);
    for(int j=0;j<4;j++){
        compare<<<1280,256,0,q>>>((const unsigned*)src[j],(j+71)*0x01010101u,bytes[j]/4,bad);
        CHECK450(cudaPeekAtLastError());
    }
    CHECK450(cudaStreamSynchronize(q));
    unsigned errors;CHECK450(cudaMemcpy(&errors,bad,4,cudaMemcpyDeviceToHost));
    assert(!errors);
    for(C*p:src)CHECK450(cudaFree(p));
    CHECK450(cudaFree(order));CHECK450(cudaFree(flag));CHECK450(cudaFree(mode));CHECK450(cudaFree(bad));
    CHECK450(cudaStreamDestroy(q));
    printf("verified450 %d %lld\n",launches,sum);
}
