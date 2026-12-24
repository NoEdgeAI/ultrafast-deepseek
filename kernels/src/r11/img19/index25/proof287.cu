// Standalone ABI check. Synthetic non-contiguous K, alternating valid and
// invalid pages, offset, tail window, invalid row ranges and stride padding.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cstring>
#include <dlfcn.h>
#define TRY(x) do{int z=(x);if(z){printf("line %d status %d\n",__LINE__,z);return 5;}}while(0)
using V=void*;
using Old=int(*)(V,V,V,V,V,V,V,V,int,int,int,int,int,int,int,int,int,int,int,int,int,cudaStream_t);
using New=int(*)(V,V,V,V,V,V,V,V,V,int,int,int,int,int,int,int,int,int,int,cudaStream_t);
static void* find(const char*n,const char*sym){
    auto l=dlopen(n,RTLD_NOW|RTLD_LOCAL);
    if(!l)exit(32);auto p=dlsym(l,sym);if(!p)exit(33);return p;
}
static V mem(size_t bytes,int value){
    V p;if(cudaMalloc(&p,bytes))exit(6);
    if(cudaMemset(p,value,bytes))exit(7);
    return p;
}
int main(){
    Old old=(Old)find("./libconvert261.so","prompt261");
    New fn=(New)find("./libwindow287.so","scanPrefill287");
    int cards;TRY(cudaGetDeviceCount(&cards));if(cards!=1)return 2;
    cudaStream_t s;TRY(cudaStreamCreate(&s));
    long long checks=0;int cases=0;
    constexpr int cap=36575,pitch=68352;
    V cache=mem(size_t(cap)*pitch,0x73);
    for(int page:{64,128})for(int width:{303,8199,32801})for(int m:{3,13}){
        const int np=(width+page-1)/page,sk=page*68+64,sw=37,so=width+53;
        std::vector<int> tab(np),ends(m),starts(m);
        for(int i=0;i<np;i++)tab[i]=i%7==2?-1:i%7==3?np+10:np-1-i;
        for(int i=0;i<m;i++){ends[i]=i==0?0:width-(i%5);starts[i]=i%3==1?7:0;}
        int cu[2]={5,width};
        const int n=m*so;
        V q=mem(m*8192,0x3c),k=mem(sk*np,0x73),w=mem(sw*m*4,0x3e),
          t=mem(np*4,0),e=mem(m*4,0),b=mem(m*4,0),c=mem(8,0),
          gv=mem(4*n,0xdc),nv=mem(4*n,0xdc);
        TRY(cudaMemcpy(t,tab.data(),np*4,cudaMemcpyHostToDevice));
        TRY(cudaMemcpy(e,ends.data(),m*4,cudaMemcpyHostToDevice));
        TRY(cudaMemcpy(b,starts.data(),m*4,cudaMemcpyHostToDevice));
        TRY(cudaMemcpy(c,cu,8,cudaMemcpyHostToDevice));
        TRY(old(q,k,w,t,e,b,c,gv,m,width,page,np,np,sk,sw,so,0,0,64,128,4,s));
        TRY(cudaStreamSynchronize(s));
        std::vector<uint32_t> gold(n),test(n);
        TRY(cudaMemcpy(gold.data(),gv,n*4,cudaMemcpyDeviceToHost));
        // Every valid page is mapped into the last few hundred high pages.
        // The test creates distinct signed FP4 nibbles in paired physical pages.
        std::vector<int> high(tab);
        for(int a=0;a<np;a++)high[a]=tab[a]<0?-1:tab[a]>=np?cap+10:cap-1-tab[a];
        for(int a=0;a<np;a++){
            int byte=0x13+(a%64);
            TRY(cudaMemset((char*)cache+size_t(cap-1-a)*pitch,byte,64*page));
            TRY(cudaMemset((char*)k+size_t(a)*sk,byte,64*page));
        }
        TRY(old(q,k,w,t,e,b,c,gv,m,width,page,np,np,sk,sw,so,0,0,64,128,4,s));
        TRY(cudaStreamSynchronize(s));
        TRY(cudaMemcpy(gold.data(),gv,n*4,cudaMemcpyDeviceToHost));
        TRY(cudaMemcpy(t,high.data(),np*4,cudaMemcpyHostToDevice));
        for(int opt:{0,2,3,6,9,11}){
            int win=width<1000?256:32768;
            void* scratch=nullptr;TRY(cudaMalloc(&scratch,win*256+win/2));
            TRY(cudaMemset(nv,0xdc,4*n));
            TRY(fn(q,cache,w,t,e,b,c,nv,scratch,m,width,page,np,cap,pitch,sw,so,win,opt,s));
            TRY(cudaStreamSynchronize(s));
            TRY(cudaMemcpy(test.data(),nv,n*4,cudaMemcpyDeviceToHost));
            if(test!=gold){printf("different %d %d %d %d\n",m,width,page,opt);return 8;}
            TRY(cudaFree(scratch));checks+=n;cases++;
        }
        for(V p:{q,k,w,t,e,b,c,gv,nv})TRY(cudaFree(p));
    }
    TRY(cudaFree(cache));TRY(cudaStreamDestroy(s));TRY(cudaDeviceReset());
    printf("tested %d outputs %lld\n",cases,checks);
    return 0;
}
