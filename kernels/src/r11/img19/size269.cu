#include "link.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <unistd.h>
#include <pthread.h>
#include <sys/mman.h>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cstdio>
#include <random>
using namespace std;
using arfn=int(*)(void*,void*,void*,void*,void*,int,int,int,int,cudaStream_t);
#define API(sym) extern "C" int sym(void*,void*,void*,void*,void*,int,int,int,int,cudaStream_t)
extern "C" void* create_pipe();
extern "C" void release_pipe(void*);
extern "C" int pipeline(void*,void*,void*,void*,void*,int,int,int,int,cudaStream_t,void*,int,int);
extern "C" int fused_op(void*,void*,void*,void*,void*,int,int,int,int,cudaStream_t,int,int,int);
API(small_gather); API(cpu_reduce); API(large_ar); API(host_gather);
#define C(e) do{auto st_=(e);if(st_){fprintf(stderr,"FAIL line %d CUDA %d %s\n",__LINE__,(int)st_,cudaGetErrorString((cudaError_t)st_));exit(2);}}while(0)
using Timer=chrono::steady_clock;
void cpu(int n){
 cpu_set_t cpus;CPU_ZERO(&cpus);CPU_SET(n,&cpus);
 if(pthread_setaffinity_np(pthread_self(),sizeof(cpus),&cpus)) abort();
}
int main(int argc,char** argv){
 const int limit=4096,unit=10240,mode=3,aff=-7;
 const size_t stride=unit*limit;
 const size_t total=10*stride+HDR;
 const int repeats=3;
 int ndev;C(cudaGetDeviceCount(&ndev));if(ndev!=1)return 3;
 void *base=mmap(nullptr,total,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
 if(base==MAP_FAILED)abort();
 char *p=(char*)base;
 int n0=getenv("P102_NUMA0")?atoi(getenv("P102_NUMA0")):2;
 int nalloc=getenv("P102_FIRST")?atoi(getenv("P102_FIRST")):n0;
 for(int r=0;r<10;r++){
  cpu((r==9||r<nalloc)?28:124);
  memset(p+HDR+stride*r,0,stride);
 }
 cpu(114);memset(p,0,HDR);cpu(48);
 printf("n0 %d nalloc %d\n",n0,nalloc);
 void *x[8],*y[8],*seq[8],*ptr[8];
 cudaStream_t stream[8];void* pipe[8]={};
 C(cudaSetDevice(0));
 C(cudaHostRegister(base,total,cudaHostRegisterMapped|cudaHostRegisterPortable));
 size_t outsize=(mode==2||mode==5)?stride*8:stride;
 for(int i=0;i<1;i++){
  C(cudaSetDevice(i));pipe[i]=create_pipe();C(cudaHostGetDevicePointer(ptr+i,base,0));
  C(cudaStreamCreateWithFlags(stream+i,cudaStreamNonBlocking));C(cudaMalloc(x+i,stride));C(cudaMalloc(y+i,outsize));C(cudaMalloc(seq+i,128));C(cudaMemset(seq[i],0,128));
 }

 size_t free,total_bytes; C(cudaMemGetInfo(&free,&total_bytes));
 for(int j=0;j<24;j++){
    cudaGraph_t graph;cudaGraphExec_t g;
    C(cudaStreamBeginCapture(stream[0],cudaStreamCaptureModeRelaxed));
    for(int u=0;u<2;u++){
       C(pipeline(x[0],y[0],ptr[0],base,seq[0],0,4090*10240,stride,32,stream[0],pipe[0],1048576,0));
    }
    C(cudaStreamEndCapture(stream[0],&graph));C(cudaGraphInstantiate(&g,graph,0));
    C(cudaGraphUpload(g,stream[0]));C(cudaStreamSynchronize(stream[0]));
    size_t now,tot;C(cudaMemGetInfo(&now,&tot));free=min(free,now);
    C(cudaGraphExecDestroy(g));C(cudaGraphDestroy(graph));
 }
 printf("minfree %zu\n",free>>20);fflush(stdout);
 release_pipe(pipe[0]);C(cudaHostUnregister(base));munmap(base,total);return 0;
}
