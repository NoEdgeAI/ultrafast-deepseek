#include <cuda_runtime.h>
#include <vector>
#include <array>
#include <algorithm>
#include <numeric>
#include <cassert>
#include <cstdio>
#include <dlfcn.h>
#include "predict.cuh"
#include "read18.cuh"
#define OK(x) do{int rc=(x);if(rc!=0){fprintf(stderr,"line %d returned %d\n",__LINE__,rc);return 2;}}while(0)
using u=unsigned char;
using Init=int(*)(const int*,int*,int*,int*,const void*,void*,int,int,cudaStream_t,const RouteBook18*);
using Warm=int(*)(const WarmList*,const int*,int,int,const ReadBook18*,cudaStream_t);
int main(int argc,char**argv){
    int cards;OK(cudaGetDeviceCount(&cards));assert(cards==1);OK(cudaSetDevice(0));
    auto h=dlopen("./librecent.so",RTLD_NOW|RTLD_LOCAL);
    assert(h);
    auto init=reinterpret_cast<Init>(dlsym(h,"recent18"));
    auto read=reinterpret_cast<Warm>(dlsym(h,"pause18"));
    assert(init&&read);
    const bool warm=argc==2;
    std::vector<int*> buf;
    for(auto n:{384,8,384,1,48,384,48,1,1}){
        int*p=nullptr;OK(cudaMalloc(&p,4*n));OK(cudaMemset(p,0,4*n));buf.push_back(p);
    }
    int*route=buf[4];
    RouteBook18 b{buf[0],buf[1],buf[2],buf[3],2,3};
    u *in,*out,*gate=nullptr,*up=nullptr,*dn=nullptr;
    OK(cudaMalloc(&in,81920));OK(cudaMemset(in,0x38,81920));
    OK(cudaMalloc(&out,81920));
    if(warm){
        OK(cudaMalloc(&up,384*1638400));OK(cudaMemset(up,0x21,384*1638400));
        OK(cudaMalloc(&dn,384*819200));OK(cudaMemset(dn,0x14,384*819200));
        OK(cudaMalloc(&gate,5*4096));OK(cudaMemset(gate,0x39,5*4096));
    }
    int flag=7;
    OK(cudaMemcpy(buf[8],&flag,4,cudaMemcpyHostToDevice));
    std::array<int,384> hist{},prior{},check{},order{};
    for(int j=0;j<6;j++)prior[383-j*67]=8*(6-j);
    OK(cudaMemcpy(buf[2],prior.data(),384*4,cudaMemcpyHostToDevice));
    int clips=0;
    for(int j=0;j<28;j++){
        int m=4+j%5;
        int enabled=j%13!=11;
        OK(cudaMemcpy(buf[3],&enabled,4,cudaMemcpyHostToDevice));
        int ids[48]={};
        if(enabled)for(int&x:hist)x=x*2>>2;
        for(int t=0;t<6*m;t++){
            ids[t]=j%4==0?383-(t%6)*67:((t*17+121*j+383)%384);
            if(enabled)hist[ids[t]]+=8;
        }
        OK(cudaMemcpy(route,ids,4*6*m,cudaMemcpyHostToDevice));
        OK(init(route,buf[5],buf[6],buf[7],in,out,m,256,nullptr,&b));
        OK(cudaDeviceSynchronize());
        OK(cudaMemcpy(check.data(),buf[0],384*4,cudaMemcpyDeviceToHost));assert(check==hist);
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int a,int b){return prior[a]+3*hist[a]>prior[b]+3*hist[b];});
        OK(cudaMemcpy(check.data(),buf[1],5*4,cudaMemcpyDeviceToHost));
        for(int t=0;t<5;t++)assert(check[t]==order[t]);
        if(warm){
            WarmList w={};
            for(int z=0;z<5;z++)w.span[w.count++]={gate+4096*z,4096,0};
            for(int z=0;z<2;z++)w.span[w.count++]={up+1638400*(383-67*z),1638400,0};
            w.unused=2;
            ReadBook18 r{up,dn,buf[1],buf[3],5,j%2==0?5:0};
            OK(read(&w,buf[8],3000,64,&r,nullptr));
            OK(cudaDeviceSynchronize());
        }
        clips++;
    }
    for(auto x:buf)OK(cudaFree(x));
    for(auto x:{in,out,gate,up,dn})if(x)OK(cudaFree(x));
    OK(cudaDeviceSynchronize());
    printf("checked %d examples, reads=%d\n",clips,int(warm));return 0;
}
