// Independent public ABI and bound check. Exercise fast and fallback tiles, 
// partial rows, invalid block IDs, and >2 GiB physical address offsets.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
#include <cassert>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include <dlfcn.h>
using V=void*;
using Old=int(*)(V,V,V,V,V,V,V,V,V,int,int,int,int,int,int,int,int,int,int,cudaStream_t);
using New=int(*)(V,V,V,V,V,V,V,V,V,V,int,int,int,int,int,int,int,int,int,int,cudaStream_t);
#define TRY317(c) do{int e_=(c);if(e_){printf("status317 %d %d\n",__LINE__,e_);return 7;}}while(0)
static V buffer(size_t n,unsigned init){
    V v=nullptr;if(cudaMalloc(&v,n)||cudaMemset(v,init,n))std::exit(2);return v;
}
static V sym(const char*f,const char*t){
    auto lib=dlopen(f,RTLD_NOW|RTLD_LOCAL);if(!lib)std::exit(3);auto x=dlsym(lib,t);if(!x)std::exit(4);return x;
}
int main(int argc,char**argv){
    assert(getenv("SIDELAB512")&&strcmp(getenv("SIDELAB512"),"on")==0);
    assert(getenv("CUDA_VISIBLE_DEVICES")&&strcmp(getenv("CUDA_VISIBLE_DEVICES"),"3")==0);
    bool mini=argc==2;
    int devices=0;TRY317(cudaGetDeviceCount(&devices));assert(devices==1);
    size_t free,total;TRY317(cudaMemGetInfo(&free,&total));assert(free>(5200ull<<20));
    auto old=(Old)sym("../index25/libwindow287.so","scanPrefill287");
    auto test=(New)sym("./libscore512.so","guarded512");
    cudaStream_t s;TRY317(cudaStreamCreate(&s));
    int pitch=mini?8768:68352,cap=mini?512:36575;
    V cache=buffer(size_t(pitch)*cap,0);
    long long checked=0;int count=0,fast=0,slow=0;
    const std::vector<int> widths=mini?std::vector<int>{5}:std::vector<int>{4,65};
    const std::vector<int> spans=mini?std::vector<int>{547,1031}:std::vector<int>{547,8199,32817};
    for(int page:{64,128})for(int n:widths)for(int extent:spans){
        const int np=(extent+page-1)/page+1,sw=35,so=extent+13,win=extent<2048?256:32768;
        std::vector<uint32_t> tab(np),q(n*2048);
        std::vector<int> start(n),end(n);
        std::vector<float>w(n*sw);
        for(int i=0;i<np;i++)tab[i]=i%97==11?cap+1:i%31==3?0xffffffffU:cap-1-i;
        tab.at(std::min(np-1,6))=mini?cap/2:(1ull<<31)/pitch+1;
        for(int i=0;i<n;i++){start[i]=i%4==1?5:0;end[i]=i==0?0:extent-i%8;}
        for(int i=0;i<int(w.size());i++)w[i]=float((i*11+4)%31-15)/8.f;
        int cu[2]={4,extent};
        V pages=buffer(np*4,0),ends=buffer(n*4,0),begins=buffer(n*4,0),loc=buffer(8,0);
        V query=buffer(q.size()*4,0),weights=buffer(n*sw*4,0),gold=buffer(n*so*4,0xb3),ans=buffer(n*so*4,0xb3);
        V temp0=buffer(win*257,0),temp=buffer(win*389+n*4228+4,0),stats=buffer(16,0);
        TRY317(cudaMemcpy(pages,tab.data(),np*4,cudaMemcpyHostToDevice));
        TRY317(cudaMemcpy(ends,end.data(),n*4,cudaMemcpyHostToDevice));
        TRY317(cudaMemcpy(begins,start.data(),n*4,cudaMemcpyHostToDevice));
        TRY317(cudaMemcpy(loc,cu,8,cudaMemcpyHostToDevice));
        TRY317(cudaMemcpy(weights,w.data(),n*sw*4,cudaMemcpyHostToDevice));
        for(int i=0;i<np;i++)if(tab[i]<unsigned(cap)){
            char* raw=(char*)cache+size_t(pitch)*tab[i];
            TRY317(cudaMemset(raw,(i*71+0x31)&255,64*page));
            TRY317(cudaMemset(raw+64*page,120+(i%4),4*page));
        }
        std::vector<uint32_t>a(n*so),b(n*so);
        for(int trap:{0,1,2}){
            for(int i=0;i<int(q.size());i++)q[i]=0x3f00bf80U ^ ((i*9+3)%5==1?0x80008000U:0);
            if(trap==1)for(int r=0;r<n;r+=3)q[r*2048]=0x3f001a00U;
            if(trap==2){
                char* ptr=(char*)cache+(cap-1ull)*pitch;
                TRY317(cudaMemset(ptr,0x77,64));
                TRY317(cudaMemset(ptr+64*page,101,1));
            }
            TRY317(cudaMemcpy(query,q.data(),q.size()*4,cudaMemcpyHostToDevice));
            TRY317(old(query,cache,weights,pages,ends,begins,loc,gold,temp0,n,extent,page,np,cap,pitch,sw,so,win,3,s));
            TRY317(cudaStreamSynchronize(s));TRY317(cudaMemcpy(a.data(),gold,n*so*4,cudaMemcpyDeviceToHost));
            for(int option=0;option<24;option++){
                TRY317(cudaMemset(stats,0,16));TRY317(cudaMemset(ans,0xb3,n*so*4));
                TRY317(test(query,cache,weights,pages,ends,begins,loc,ans,temp,stats,n,extent,page,np,cap,pitch,sw,so,win,option,s));
                TRY317(cudaStreamSynchronize(s));TRY317(cudaMemcpy(b.data(),ans,n*so*4,cudaMemcpyDeviceToHost));
                if(a!=b){printf("unequal %d %d %d %d %d\n",n,extent,page,option,trap);return 8;}
                int c[4]{};
                TRY317(cudaMemcpy(c,stats,16,cudaMemcpyDeviceToHost));
                if(trap==0){assert(c[0]==0&&c[1]==0);fast++;}
                if(trap==1){assert(c[0]>0);slow++;}
                if(trap==2){assert(c[1]>0);slow++;}
                checked+=n*so;count++;
            }
        }
        for(V z:{pages,ends,begins,loc,query,weights,gold,ans,temp0,temp,stats})TRY317(cudaFree(z));
    }
    TRY317(cudaFree(cache));TRY317(cudaStreamDestroy(s));
    printf("verified512 %d %lld fast %d guarded %d\n",count,checked,fast,slow);
}
