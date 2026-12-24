#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdio.h>
#include <chrono>
#include <vector>
#include <algorithm>
#include <cstring>
#include <sys/mman.h>
#include <pthread.h>
#include <unistd.h>
constexpr int HDR=65536,MAXBLOCK=12;
template<int STRIDE,int DELAY> __device__ __forceinline__ void meet(unsigned char *buf,int rank,int gen,int ph){
 int t=threadIdx.x;
 unsigned* row=(unsigned*)buf+((ph*2+(gen&1))*MAXBLOCK+blockIdx.x)*8*STRIDE;
 if(t==0)asm volatile("st.release.sys.global.u32 [%0], %1;"::"l"(row+rank*STRIDE),"r"(gen):"memory");
 if(t<8&&t!=rank){
  unsigned val;auto start=clock64();
  for(;;){
   asm volatile("ld.acquire.sys.global.u32 %0, [%1];":"=r"(val):"l"(row+t*STRIDE):"memory");
   if(val==gen)break;
   if(clock64()-start>12000000000ULL)asm volatile("trap;");
   if(DELAY)__nanosleep(DELAY);
  }
 }
 __syncthreads();
}
__device__ __forceinline__ uint4 sum8(const uint4 &v0,const uint4 &v1,const uint4 &v2,const uint4 &v3,const uint4 &v4,const uint4 &v5,const uint4 &v6,const uint4 &v7){
 uint4 v[8]={v0,v1,v2,v3,v4,v5,v6,v7};
 uint4 result;
 #pragma unroll
 for(int u=0;u<8;u++){
  float acc=0.f;
  #pragma unroll
  for(int r=0;r<8;r++)acc+=__bfloat162float(reinterpret_cast<__nv_bfloat16*>(v+r)[u]);
  reinterpret_cast<__nv_bfloat16*>(&result)[u]=__float2bfloat16_rn(acc);
 }
 return result;
}
template<bool DMA,int STRIDE,int DELAY,bool LOCAL>
__global__ __launch_bounds__(1024,1) void reduce(const uint4 *__restrict__ x,uint4 *__restrict__ y,unsigned char* __restrict__ ptr,unsigned* seq,int rank,int units,int slot){
 const int b=blockIdx.x,t=threadIdx.x;
 const int begin=units*b/gridDim.x,end=units*(b+1)/gridDim.x;
 const int left=begin+(end-begin)*rank/8,right=begin+(end-begin)*(rank+1)/8;
 unsigned g=seq[b]+1;
 auto *src=(uint4*)(ptr+HDR);auto *dst=src+slot*8;
 if(!DMA){
  for(int j=begin+t;j<end;j+=blockDim.x)src[rank*slot+j]=x[j];
  __threadfence_system();__syncthreads();
 }
 meet<STRIDE,DELAY>(ptr,rank,g,0);
 for(int j=left+t;j<right;j+=blockDim.x){
  uint4 reg[8];
  #pragma unroll
  for(int k=0;k<8;k++)reg[k]=(k==rank?x[j]:src[k*slot+j]);
  uint4 res=sum8(reg[0],reg[1],reg[2],reg[3],reg[4],reg[5],reg[6],reg[7]);
  dst[j]=res;
  if(LOCAL)y[j]=res;
 }
 __threadfence_system();__syncthreads();
 meet<STRIDE,DELAY>(ptr,rank,g,1);
 if(LOCAL){
  for(int j=begin+t;j<left;j+=blockDim.x)y[j]=dst[j];
  for(int j=right+t;j<end;j+=blockDim.x)y[j]=dst[j];
 }else{
  for(int j=begin+t;j<end;j+=blockDim.x)y[j]=dst[j];
 }
 if(!t)seq[b]=g;
}
extern "C" int lane_reduce(void* x,void*y,void* dv,void*host,void* seq,int rank,int bytes,int slot,int blocks,int nt,int opt,cudaStream_t stream){
 if(bytes%16||bytes>slot||blocks<1||blocks>MAXBLOCK)return -1;
 if(!(opt&1)){
  auto e=cudaMemcpyAsync((unsigned char*)host+HDR+rank*slot,x,bytes,cudaMemcpyDeviceToHost,stream);
  if(e)return e;
 }
 #define R(d,s,t,l) reduce<d,s,t,l><<<blocks,nt,0,stream>>>((uint4*)x,(uint4*)y,(unsigned char*)dv,(unsigned*)seq,rank,bytes/16,slot/16)
 #define C(d,s,t) if(opt&8)R(d,s,t,false);else R(d,s,t,true)
 #define B(d,s) if(opt&4){C(d,s,160);}else{C(d,s,32);}
 #define A(d) if(opt&2){B(d,1);}else{B(d,32);}
 if(opt&1){A(false);}else{A(true);}
 return cudaPeekAtLastError();
}
#ifdef MICRO
using namespace std;
#define CK(c) do{auto ret=(c);if(ret){fprintf(stderr,"cuda status %d at line %d\n",(int)ret,__LINE__);exit(22);}}while(0)
void bindcpu(int n){cpu_set_t set;CPU_ZERO(&set);CPU_SET(n,&set);if(pthread_setaffinity_np(pthread_self(),sizeof(set),&set))abort();}
int main(int argc,char** argv){
 int placement=argc>1?atoi(argv[1]):0;
 constexpr int slot=131072;
 constexpr int bytes=HDR+9*slot;
 auto host=mmap(0,bytes,PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_SHARED,-1,0);
 bindcpu(placement&1?34:112);memset(host,0,HDR);
 for(int r=0;r<9;r++){
  bindcpu(placement&2?112:r<2?34:112);
  memset((char*)host+HDR+slot*r,0,slot);
 }
 bindcpu(30);CK(cudaSetDevice(0));CK(cudaHostRegister(host,bytes,cudaHostRegisterPortable|cudaHostRegisterMapped));
 void *x[8],*y[8],*mem[8],*seq[8];
 cudaStream_t st[8];cudaGraph_t gg[8];cudaGraphExec_t ge[8];
 vector<__nv_bfloat16> input(slot/2),ref(slot/2),out(slot/2);
 for(int i=0;i<slot/2;i++){
  float a=0.f;for(int r=0;r<8;r++)a+=float(__nv_bfloat16(float((i*17+r*19)%201-99)/11.0f));
  ref[i]=a;
 }
 for(int r=0;r<8;r++){
  CK(cudaSetDevice(r));CK(cudaHostGetDevicePointer(mem+r,host,0));CK(cudaStreamCreateWithFlags(st+r,cudaStreamNonBlocking));
  CK(cudaMalloc(x+r,slot));CK(cudaMalloc(y+r,slot));CK(cudaMalloc(seq+r,128));
  for(int i=0;i<slot/2;i++)input[i]=float((i*17+r*19)%201-99)/11.0f;
  CK(cudaMemcpy(x[r],input.data(),slot,cudaMemcpyHostToDevice));
 }
 int reps=argc>2?atoi(argv[2]):5;
 int rows=argc>3?atoi(argv[3]):8;
 int n=rows*10240;
 int loops=3,roll=32;
 for(int opt:{0,2,4,6,8,10,1,3,5,7}){
  for(int blocks:{1,2,3,4,6,8}){
   for(int nt:{1024,512,256}){
    if(nt<512&&blocks<3)continue;
    if(nt==1024&&blocks>=6)continue;
    memset(host,0,HDR);
    for(int r=0;r<8;r++){
     CK(cudaSetDevice(r));CK(cudaMemset(seq[r],0,128));CK(cudaDeviceSynchronize());
     CK(cudaStreamBeginCapture(st[r],cudaStreamCaptureModeRelaxed));
     for(int j=0;j<roll;j++)CK(lane_reduce(x[r],y[r],mem[r],host,seq[r],r,n,slot,blocks,nt,opt,st[r]));
     CK(cudaStreamEndCapture(st[r],gg+r));CK(cudaGraphInstantiate(ge+r,gg[r],0));
    }
    vector<double> times;
    for(int run=0;run<=reps;run++){
     auto start=chrono::steady_clock::now();
     for(int it=0;it<loops;it++)for(int r=0;r<8;r++){CK(cudaSetDevice(r));CK(cudaGraphLaunch(ge[r],st[r]));}
     for(int r=0;r<8;r++){CK(cudaSetDevice(r));CK(cudaStreamSynchronize(st[r]));}
     if(run)times.push_back(chrono::duration<double>(chrono::steady_clock::now()-start).count()*1e6/(roll*loops));
    }
    sort(times.begin(),times.end());
    for(int r=0;r<8;r++){
     CK(cudaSetDevice(r));CK(cudaMemcpy(out.data(),y[r],n,cudaMemcpyDeviceToHost));
     if(memcmp(out.data(),ref.data(),n)){fprintf(stderr,"mismatch rank=%d opt=%d blocks=%d nt=%d\n",r,opt,blocks,nt);exit(1);}
     CK(cudaGraphExecDestroy(ge[r]));CK(cudaGraphDestroy(gg[r]));
    }
    printf("%.3f %d %d %d %d %d %.3f\n",times[times.size()/2],placement,rows,opt,blocks,nt,times[0]);fflush(stdout);
   }
  }
 }
 return 0;
}
#endif
