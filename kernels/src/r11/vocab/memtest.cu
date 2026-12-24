#include <initializer_list>
#include <cassert>
#include <cstdio>
#include <cuda_runtime.h>
#include <cstdint>
extern "C" int prepare_head(const void*,void*,void*,int,int,cudaStream_t);
extern "C" int expand15(const void*,void*,int,int,cudaStream_t);
extern "C" int project15(const void*,const void*,void*,int,int,int,cudaStream_t);
#define REQUIRE(expr) do{int e=(int)(expr);if(e){printf("FAIL %d at %d\n",e,__LINE__);return 4;}}while(0)
int main(){
    int ndev;REQUIRE(cudaGetDeviceCount(&ndev));if(ndev!=1)return 1;
    int tested=0;
    for(int rank: {0,6,7}){
        int delta=224*rank;
        int valid=rank<7?16384:14592;
        int height=delta+16384;
        int n=delta+valid;
        int bytes=height*8320;
        unsigned char *x,*p,*w,*orig,*y;
        int*err;
        REQUIRE(cudaMalloc(&w,height*10240));REQUIRE(cudaMalloc(&orig,height*10240));
        REQUIRE(cudaMalloc(&p,bytes));REQUIRE(cudaMalloc(&err,8));
        REQUIRE(cudaMemset(w,0x38,height*10240));REQUIRE(cudaMemset(err,0,8));REQUIRE(cudaMemset(p,0,bytes));
        if(prepare_head(w,p,err,n,bytes/2,nullptr)!=-71)return 5;
        REQUIRE(prepare_head(w,p,err,n,bytes,nullptr));
        REQUIRE(expand15(p,orig,n,height,nullptr));int a[2];
        REQUIRE(cudaMemcpy(a,err,8,cudaMemcpyDeviceToHost));
        if(a[0]||a[1])return 9;
        for(int m=2;m<=8;m++){
            REQUIRE(cudaMalloc(&x,10240*m));REQUIRE(cudaMemset(x,0x34,10240*m));
            REQUIRE(cudaMalloc(&y,2*16384*m));
            REQUIRE(project15(x,p+8320*delta,y,m,valid,16384,nullptr));REQUIRE(cudaDeviceSynchronize());
            REQUIRE(cudaFree(y));
            REQUIRE(cudaMalloc(&y,2*16160*m));
            REQUIRE(project15(x,p,y,m,16160,16160,nullptr));REQUIRE(cudaDeviceSynchronize());
            REQUIRE(cudaFree(y));REQUIRE(cudaFree(x));tested+=2;
        }
        REQUIRE(cudaFree(w));REQUIRE(cudaFree(p));REQUIRE(cudaFree(orig));REQUIRE(cudaFree(err));
    }
    printf("checked views %d\n",tested);
}
