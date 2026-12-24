// Test only selected shapes, including a partially occupied final warp.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cassert>
#include <cstdlib>
#include <initializer_list>
#include <dlfcn.h>
using V=void*;
using Func=int(*)(V,V,V,V,V,V,int,int,int,int,cudaStream_t);
#define VERIFY(v) do{int ec_=(v);if(ec_){printf("failure %d %d\n",__LINE__,ec_);return 1;}}while(0)
V buffer(size_t bytes,int x){
    V s;
    if(cudaMalloc(&s,bytes)||cudaMemset(s,x,bytes))exit(3);
    return s;
}
int main(){
    int ndev;VERIFY(cudaGetDeviceCount(&ndev));assert(ndev==1);
    auto lib=dlopen("./libbulk339.so",RTLD_NOW|RTLD_LOCAL);assert(lib);
    auto f=(Func)dlsym(lib,"bulk339");assert(f);
    int passed=0;
    for(int mode:{4,10,22,34}){
        for(int m:{33,96,219,2042}){
            int k=m>2000?32:288,n=m>2000?64:192;
            size_t need=size_t((m+15)/16)*(k/32)*528;
            V x=buffer(m*k,0x37),xs=buffer(m*k/32,122),w=buffer(k*n,0x39),ws=buffer(n*k/32,122);
            V tmp=buffer(need,0),out=buffer(2*m*n,0x4f);
            VERIFY(f(x,xs,w,ws,out,tmp,m,k,n,mode,nullptr));
            VERIFY(cudaDeviceSynchronize());
            assert(f(x,xs,w,ws,out,tmp,m,k,n+1,mode,nullptr)==-1);
            assert(f(x,xs,w,ws,out,tmp,m,k+1,n,mode,nullptr)==-1);
            assert(f(x,xs,w,ws,out,(char*)tmp+1,m,k,n,mode,nullptr)==-1);
            for(auto p:{x,xs,w,ws,tmp,out})VERIFY(cudaFree(p));
            ++passed;
        }
    }
    printf("verified339 %d shapes\n",passed);
    return 0;
}
