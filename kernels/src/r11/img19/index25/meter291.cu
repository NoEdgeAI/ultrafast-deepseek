// Isolated synthetic device data and private pinned ring. No model access.
#include "link291.h"
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>
#include <sched.h>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cassert>
using V=void*;
using Op=int(*)(V,V,V,V,V,int,int,int,int,cudaStream_t);
using clk=std::chrono::steady_clock;
constexpr int cap=4096, pitch=6400,stride=pitch*cap,large=8*cap*1536;
#define TRY(expr) do{int z=(expr);if(z){fprintf(stderr,"failure line %d status %d\n",__LINE__,z);exit(2);}}while(0)
void pin(int n){
    cpu_set_t s;CPU_ZERO(&s);CPU_SET(n,&s);
    if(sched_setaffinity(0,sizeof(s),&s)!=0)exit(5);
}
__device__ unsigned mock(int rank,int n,int pos,int k){
    return uint32_t((uint32_t(pos)+0x134fd7U)*123521u)^uint32_t(rank*99121487)^uint32_t(n*1773)^uint32_t(k*317124541);
}
__global__ void fill(unsigned *out,int n,int width,int rank,int k){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<width)out[i]=mock(rank,n,i,k);
}
__global__ void test(const unsigned *x,unsigned *bad,int n,int width,int rank,int k,int kind,int perrank,int off){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=width)return;
    if(kind==4&&rank>0){if(x[i]!=0x55555555u)atomicAdd(bad,1);return;}
    int issuer=i/perrank;int position=i-issuer*perrank+off;
    if(x[i]!=mock(issuer,n,position,k))atomicAdd(bad,1);
}
struct Card{V dev,in,out,seq;cudaStream_t stream;unsigned*bad;};
Op readop(void*lib,const char*name){auto p=dlsym(lib,name);if(!p)exit(3);return(Op)p;}
int main(int argc,char**argv){
    int count=0;TRY(cudaGetDeviceCount(&count));
    if(count!=8)return 3;
    auto old=dlopen("../../../engine/engram/libbridge.so",RTLD_NOW|RTLD_LOCAL);
    auto lib=dlopen("./libexchange291.so",RTLD_NOW|RTLD_LOCAL);
    if(!old||!lib)return 4;
    Op fn[5]={readop(old,"host_gather"),readop(old,"gather_by_rows"),readop(old,"host_gather"),readop(lib,"take_heads291"),readop(lib,"collect_root291")};
    const int extent=8*stride+HDR;
    void*h=mmap(0,extent,PROT_READ|PROT_WRITE,MAP_SHARED|MAP_ANONYMOUS,-1,0);if(h==MAP_FAILED)return 6;
    for(int i=0;i<8;i++){pin(i<2?18:114);memset((char*)h+HDR+i*stride,0,stride);}
    pin(114);memset(h,0,HDR);pin(48);
    TRY(cudaSetDevice(0));TRY(cudaHostRegister(h,extent,cudaHostRegisterMapped|cudaHostRegisterPortable));
    Card c[8]{};size_t spare=1ull<<38;
    for(int i=0;i<8;i++){
        auto&a=c[i];TRY(cudaSetDevice(i));TRY(cudaHostGetDevicePointer(&a.dev,h,0));
        TRY(cudaStreamCreateWithFlags(&a.stream,cudaStreamNonBlocking));
        size_t av,tot;TRY(cudaMemGetInfo(&av,&tot));
        if(av<(440ull<<20))return 14;
        TRY(cudaMalloc(&a.seq,128));TRY(cudaMemset(a.seq,0,128));
        TRY(cudaMalloc(&a.bad,128));TRY(cudaMemset(a.bad,0,128));
        TRY(cudaMalloc(&a.in,stride));TRY(cudaMalloc(&a.out,large));
        TRY(cudaDeviceSynchronize());TRY(cudaMemGetInfo(&av,&tot));spare=std::min(spare,av);
    }
    auto sync=[&]{for(int i=0;i<8;i++){TRY(cudaSetDevice(i));TRY(cudaStreamSynchronize(c[i].stream));}};
    auto step=[&](int n,int kind,int iter,bool check){
        for(int i=0;i<8;i++){
            auto&a=c[i];TRY(cudaSetDevice(i));
            int span=(n+7)/8;
            int valid=std::min(span,n-i*span);
            int unit=kind==1?6400:(kind==0||kind==3?1536:10256);
            bool subset=kind==1||kind==3;
            int sent=unit*(kind==2||kind==4?span:n);
            int part=subset?unit*valid:sent;
            assert(valid>0&&part*8<=large&&sent<=stride);
            if(check){
                fill<<<(sent/4+255)/256,256,0,a.stream>>>((unsigned*)a.in,n,sent/4,i,iter);
                TRY(cudaMemsetAsync(a.out,0x55,part*8,a.stream));
            }
            if(kind==0||kind==2){
                TRY(fn[kind](a.in,a.out,a.dev,h,a.seq,i,sent,stride,0,a.stream));
            }else{
                TRY(fn[kind](a.in,a.out,a.dev,h,a.seq,i,n,unit,stride,a.stream));
            }
            if(check){
                int off=subset?i*span*unit/4:0;
                test<<<(part*2+255)/256,256,0,a.stream>>>((unsigned*)a.out,a.bad,n,part*2,i,iter,kind,part/4,off);
                TRY(cudaPeekAtLastError());
            }
        }
    };
    long long compared=0;int trials=0;
    for(int n:{1280,1920,2170,3072,4089,4096,4090}){
        for(int kind:{0,1,2,3,4}){
            for(int j=0;j<3;j++)step(n,kind,j,true);
            sync();
            for(int i=0;i<8;i++){
                unsigned error=0;TRY(cudaSetDevice(i));TRY(cudaMemcpy(&error,c[i].bad,4,cudaMemcpyDeviceToHost));
                if(error){printf("mismatch %d %d %d %u\n",n,kind,i,error);return 9;}
                int part=(kind==0?1536*n:(kind==1||kind==3)?(kind==1?6400:1536)*std::min((n+7)/8,n-i*((n+7)/8)):10256*((n+7)/8));
                compared+=3ll*part*2;
            }
            std::vector<double> v;
            for(int t=0;t<7;t++){
                auto a=clk::now();
                for(int j=0;j<3;j++)step(n,kind,t,false);
                sync();
                v.push_back(std::chrono::duration<double,std::micro>(clk::now()-a).count()/3.);
            }
            std::sort(v.begin(),v.end());trials++;
            printf("time %d %d %.3f %.3f %.3f\n",n,kind,v[3],v[0],v[6]);fflush(stdout);
        }
    }
    printf("verified291 %d %lld %zu\n",trials,compared,spare>>20);
    TRY(cudaSetDevice(0));TRY(cudaHostUnregister(h));munmap(h,extent);return 0;
}
