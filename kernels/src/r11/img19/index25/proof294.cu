#include <cuda_runtime.h>
#include <dlfcn.h>
#include <stdint.h>
#include <vector>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#define TRY(x) do{int z=(x);if(z){printf("error line %d %d\n",__LINE__,z);exit(3);}}while(0)
using Ptr=void*;
using Kernel=int(*)(Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,int,int,int,int,int,cudaStream_t);
template<class T>T* gpu(int count){
    T*p;TRY(cudaMalloc(&p,count*sizeof(T)));return p;
}
int main(){
    int devices;TRY(cudaGetDeviceCount(&devices));if(devices!=1)return 4;
    auto lib=dlopen("./libwindow294.so",RTLD_NOW|RTLD_LOCAL);
    auto launch=(Kernel)dlsym(lib,"swa294");if(!launch)return 6;
    cudaStream_t st;TRY(cudaStreamCreate(&st));
    int cases=0;uint64_t words=0;
    for(int n:{1024,1920,2170,4090})for(int page:{16,64,128})for(int width:{128,512})for(int bytes:{4,8}){
        int total=cases%3==0?n:cases%3==1?212383:1048575;
        int cap=(total+page-1)/page;
        std::vector<int> tbl(cap),slot(n),len(n),req(n),index(n*width);
        std::vector<int64_t> wide(n);
        std::vector<unsigned char> mask(n);
        for(int j=0;j<cap;j++)tbl[j]=j%11==2?-1:(j*941+17)%96263;
        for(int j=0;j<n;j++){slot[j]=j%15==0?-1:5*j;wide[j]=slot[j];}
        Ptr s=gpu<uint8_t>(bytes*n);
        int *q=gpu<int>(2),*seq=gpu<int>(1),*p=gpu<int>(cap),*r=gpu<int>(n),*l=gpu<int>(n),*y=gpu<int>(n*width),*g=gpu<int>(1);
        unsigned char*b=gpu<unsigned char>(n);int loc[2]={0,n},actualGather=0;
        TRY(cudaMemcpy(s,bytes==4?(Ptr)slot.data():(Ptr)wide.data(),bytes*n,cudaMemcpyHostToDevice));
        TRY(cudaMemcpy(q,loc,8,cudaMemcpyHostToDevice));TRY(cudaMemcpy(seq,&total,4,cudaMemcpyHostToDevice));
        TRY(cudaMemcpy(p,tbl.data(),4*cap,cudaMemcpyHostToDevice));
        TRY(launch(s,q,seq,p,r,b,y,l,g,n,width,page,cap,bytes,st));
        TRY(cudaStreamSynchronize(st));
        TRY(cudaMemcpy(req.data(),r,4*n,cudaMemcpyDeviceToHost));
        TRY(cudaMemcpy(len.data(),l,4*n,cudaMemcpyDeviceToHost));
        TRY(cudaMemcpy(index.data(),y,4*n*width,cudaMemcpyDeviceToHost));
        TRY(cudaMemcpy(mask.data(),b,n,cudaMemcpyDeviceToHost));
        TRY(cudaMemcpy(&actualGather,g,4,cudaMemcpyDeviceToHost));
        if(actualGather!=n+std::min(total-n,width-1))return 7;
        for(int j=0;j<n;j++){
            int end=total-n+j+1,lo=std::max(0,end-width);
            if(len[j]!=(slot[j]<0?0:end-lo)||req[j]||int(mask[j])!=(slot[j]>=0))return 8;
            for(int k=0;k<width;k++){
                int at=lo+k;
                int ans=slot[j]<0||at>=end?-1:tbl[at/page]*page+at%page;
                if(index[j*width+k]!=ans)return 9;
                words++;
            }
        }
        for(Ptr ptr:{s,(Ptr)q,(Ptr)seq,(Ptr)p,(Ptr)r,(Ptr)l,(Ptr)y,(Ptr)g,(Ptr)b})TRY(cudaFree(ptr));
        cases++;
    }
    TRY(cudaStreamDestroy(st));printf("verified294 %d %llu\n",cases,(unsigned long long)words);return 0;
}
