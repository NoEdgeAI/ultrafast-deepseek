// Exact codec coverage including signed zero, subnormal values, infinities,
// NaNs and bypass, before measuring any interconnect behavior.
#include "stream22.cuh"
#include "ticket22.cuh"
#include "five23.cuh"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using namespace five23;
__device__ __forceinline__ unsigned mix(unsigned v){
 v=(v^(v>>14))*0x94543217u;
 v=(v^(v>>12))*0x9b721cafu;
 return v^(v>>13);
}
__device__ __forceinline__ Raw input23(int index,int mode,U epoch){
 Raw a;
 #pragma unroll
 for(int j=0;j<5;j++){
    unsigned h=mix(31*index+int(epoch)*13u+unsigned(j)*82977);
    unsigned v=h&0x807f;
    unsigned e=121u+((h>>13)%3);
    if(mode==5)e=0;
    if(mode==6)e=1+(h>>8)%253;
    if(mode==7)e=123-__clz(h|1u);
    if(mode==8)e=103u+((h>>10)%15);
    if(mode==9)e=117u+((h>>6)%15);
    a.v[j]=j==mode?H(index):H(v|(e<<7));
 }
 return a;
}
template<int Strategy>__global__ void write23(U*p,U*extra,int n,int mode,U epoch){
 int slot=blockIdx.x*blockDim.x+threadIdx.x;
 if(slot<n){
    auto a=input23(slot,mode,epoch);unsigned g=1+(epoch-1)%3;
    post<Strategy>(p+slot,extra+slot,a,g,epoch);
 }
}
__global__ void read23(const U*p,const U*extra,int n,int mode,U epoch,unsigned*errors,Word*fault){
 int slot=blockIdx.x*blockDim.x+threadIdx.x;
 if(slot<n){
    auto expected=input23(slot,mode,epoch);
    auto active=sweep22::load(p+slot);
    unsigned id=1+(epoch-1)%3;
    if(!fresh(active,id)||fresh(active,1+id%3))atomicAdd(errors,1);
    if((active>>60&3)==3)atomicAdd(errors+1,1);
    auto received=decode(active,extra+slot,epoch,fault);
    #pragma unroll
    for(int j=0;j<5;j++)if(expected.v[j]!=received.v[j])atomicAdd(errors,1);
 }
}
#define C23(call) do{cudaError_t rc=(call);if(rc!=cudaSuccess){fprintf(stderr,"CUDA %d at %d\n",int(rc),__LINE__);return 4;}}while(0)
int main(){
 const char*dev=std::getenv("CUDA_VISIBLE_DEVICES");
 if(!dev||std::strcmp(dev,"2")!=0)return 2;
 int count;C23(cudaGetDeviceCount(&count));if(count!=1)return 3;
 size_t free,total;C23(cudaMemGetInfo(&free,&total));if(free<8ull*1024*1024*1024)return 5;
 constexpr int n=262144;U*p,*t;unsigned*bad;Word*err;
 C23(cudaMalloc(&p,n*8));C23(cudaMalloc(&t,n*8));C23(cudaMalloc(&bad,8));C23(cudaMalloc(&err,sizeof(Word)));
 C23(cudaMemset(p,0,n*8));C23(cudaMemset(t,0,n*8));C23(cudaMemset(err,0,sizeof(Word)));
 puts("style,profile,packs,exact_bits,escapes");
 for(int style:{0,1}){
   for(int mode=0;mode<10;mode++){
     unsigned long long shapes=0,passed=0;
     for(U step:std::vector<U>{1,2,3,4,5,7,9,129,355,(1ULL<<32)-1,(1ULL<<32)+1,(1ULL<<44)-2}){
        C23(cudaMemset(bad,0,8));
        if(!style)write23<0><<<n/256,256>>>(p,t,n,mode,step);
        else write23<1><<<n/256,256>>>(p,t,n,mode,step);
        read23<<<n/256,256>>>(p,t,n,mode,step,bad,err);
        unsigned status[2];U faults=0;C23(cudaGetLastError());
        C23(cudaMemcpy(status,bad,8,cudaMemcpyDeviceToHost));
        C23(cudaMemcpy(&faults,err,8,cudaMemcpyDeviceToHost));
        if(status[0]||faults)return 7;
        shapes+=n;passed+=status[1];
     }
     printf("%d,%d,%llu,%llu,%llu\n",style,mode,shapes,shapes*5*16,passed);
   }
 }
 C23(cudaFree(err));C23(cudaFree(bad));C23(cudaFree(t));C23(cudaFree(p));
 return 0;
}

