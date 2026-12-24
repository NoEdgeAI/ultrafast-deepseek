// One active device, isolated synthetic buffers, no peers or model memory.
// Dynamic state is never loaded from an untrusted path.
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <cassert>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <algorithm>
using U=unsigned;
using B=unsigned char;
using Alt=int(*)(U*,uint4*,U*,float*,int*,int*,int*,B*,B*,int*,int,int,int,cudaStream_t);
using Orig=int(*)(U*,uint4*,U*,float*,int*,int*,int*,int,int,int,int,cudaStream_t);
#define CK(Action) do{int z=(int)(Action);if(z){std::fprintf(stderr,"error%d line%d\n",z,__LINE__);exit(4);}}while(0)
template<typename T> T* allocate(size_t count){
    T* x=nullptr;
    CK(cudaMalloc(&x,count*sizeof(T)));return x;
}
__global__ void fill(U*x,int n,int seed){
    for(int i=threadIdx.x+blockDim.x*blockIdx.x;i<n;i+=gridDim.x*blockDim.x){
        U a=U(i)*1515167u+U(seed)*27291u;
        x[i]=a^(a>>17)^(a<<15);
    }
}
__global__ void test(const U*a,const U*b,int n,U*bad){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n&&a[i]!=b[i])atomicAdd(bad,1);
}
int main(int argc,char**argv){
    if(!std::getenv("CUDA_VISIBLE_DEVICES")||std::strcmp(std::getenv("CUDA_VISIBLE_DEVICES"),"3")!=0||!std::getenv("P102_READ485"))return 23;
    int sweep=argc>1&&std::strcmp(argv[1],"all")==0;
    int nCards=0;CK(cudaGetDeviceCount(&nCards));assert(nCards==1);CK(cudaSetDevice(0));
    size_t remaining,capacity;CK(cudaMemGetInfo(&remaining,&capacity));assert(remaining>(4700ull<<20));
    void* ha=dlopen("./libarrival485.so",RTLD_NOW|RTLD_LOCAL);
    void* hb=dlopen("../route80/libdirect105.so",RTLD_NOW|RTLD_LOCAL);
    assert(ha&&hb);
    Alt alt=reinterpret_cast<Alt>(dlsym(ha,"launch485"));
    Orig ref=reinterpret_cast<Orig>(dlsym(hb,"up105"));
    assert(alt&&ref);
    cudaStream_t q;CK(cudaStreamCreateWithFlags(&q,cudaStreamNonBlocking));
    U*x=allocate<U>(8*2560);uint4*w=allocate<uint4>(384*102400);
    U*meta=allocate<U>(384*12800);
    B*dn=allocate<B>(384*819200);B*scales=allocate<B>(384*25600);
    int*counts=allocate<int>(1);int*experts=allocate<int>(48);int*slots=allocate<int>(48*8);
    int*forecast=allocate<int>(16);
    constexpr int L=400240;
    float*base=allocate<float>(L);float*result=allocate<float>(L);U*bad=allocate<U>(1);
    CK(cudaMemsetAsync(x,0x3c,8*2560*4,q));
    fill<<<1024,256,0,q>>>((U*)w,384*409600,8);
    fill<<<1024,256,0,q>>>(meta,384*12800,37);
    CK(cudaMemsetAsync(dn,59,384*819200,q));
    CK(cudaMemsetAsync(scales,76,384*25600,q));
    CK(cudaMemsetAsync(bad,0,4,q));
    CK(cudaStreamSynchronize(q));
    int runs=0;int shape=0;
    for(int m=4;m<=8;m++)for(int n=6;n<=m*6;n++){
        if(!sweep&&!(m==4&&n==6)&&!(m==8&&n==48))continue;
        std::array<int,48*8> rows{};rows.fill(6*m);
        std::array<int,48> ids{};ids.fill(-1);
        std::array<int,16> hint{};
        for(int j=0;j<n;j++)ids[j]=383-((j*47)%384);
        for(int j=0;j<6*m;j++)rows[(j%n)*8+j/n]=j;
        for(int j=0;j<16;j++)hint[j]=n==48?(-1-j):(j<n?ids[j]:-1);
        int count=n*8;
        CK(cudaMemcpyAsync(counts,&count,sizeof(int),cudaMemcpyHostToDevice,q));
        CK(cudaMemcpyAsync(experts,ids.data(),sizeof(ids),cudaMemcpyHostToDevice,q));
        CK(cudaMemcpyAsync(slots,rows.data(),sizeof(rows),cudaMemcpyHostToDevice,q));
        CK(cudaMemcpyAsync(forecast,hint.data(),sizeof(hint),cudaMemcpyHostToDevice,q));
        CK(cudaMemsetAsync(base,0xff,L*4,q));
        CK(ref(x,w,meta,base,slots,experts,counts,m,1,2,2,q));
        for(int k=0;k<24;k++){
            CK(cudaMemsetAsync(result,0xff,L*4,q));
            int limit=sweep?(n+k)%17:(n==6?5:16);
            CK(alt(x,w,meta,result,slots,experts,counts,dn,scales,forecast,m,k,limit,q));
            test<<<(L+255)/256,256,0,q>>>((U*)base,(U*)result,L,bad);
            runs++;
        }
        CK(cudaStreamSynchronize(q));shape++;
    }
    assert(alt(x,w,meta,result,slots,experts,counts,dn+1,scales,forecast,4,1,16,q)==-12);
    assert(alt(x,w,meta,result,slots,experts,counts,dn,scales,forecast,4,1,17,q)==-12);
    assert(alt(x,w,meta,result,slots,experts,counts,dn,scales,forecast,4,24,16,q)==-13);
    U missed=0;CK(cudaMemcpy(&missed,bad,4,cudaMemcpyDeviceToHost));
    assert(missed==0);
    void*buffers[]={x,w,meta,dn,scales,counts,experts,slots,forecast,base,result,bad};
    for(void* p:buffers)CK(cudaFree(p));
    CK(cudaStreamDestroy(q));
    std::printf("verified485 %d %d %lld\n",shape,runs,(long long)runs*L);
}
