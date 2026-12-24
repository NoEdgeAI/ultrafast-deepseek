#include "link.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdio.h>
__device__ __forceinline__ void put(Cell* p,unsigned long long value){
    asm volatile("st.release.sys.global.u64 [%0], %1;"::"l"(p),"l"(value):"memory");
}
__device__ __forceinline__ unsigned long long get(const Cell* p){
    unsigned long long v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];":"=l"(v):"l"(p):"memory");
    return v;
}
__device__ __forceinline__ void await_flag(Flags* f, Cell* p, unsigned long long goal){
    auto start=clock64();
    while(get(p)!=goal){
        if(clock64()-start>15000000000ULL || get(&f->error)!=0) asm volatile("trap;");
        __nanosleep(128);
    }
}
__global__ void handshake398(Flags* f, unsigned* seq,int rank,unsigned bytes,int n){
    int t=threadIdx.x;
    unsigned gen=(*seq)+1;
    if(!t)put(f->ready+rank,((unsigned long long)gen<<32)|bytes);
    if(t<n)await_flag(f,f->done+t,gen);
    __syncthreads();
    if(!t)*seq=gen;
}
// The sender stream only writes host pages. Two non-blocking streams overlap
// a slice's fixed-order reduction and H2D with later D2H transfers.
struct Pipe {
 cudaStream_t reduce,recv;
 cudaEvent_t copied,ready,finish;
};
extern "C" void* create_pipe398(){
 Pipe *p=new Pipe();
 if(cudaStreamCreateWithFlags(&p->reduce,cudaStreamNonBlocking) || cudaStreamCreateWithFlags(&p->recv,cudaStreamNonBlocking) ||
    cudaEventCreateWithFlags(&p->copied,cudaEventDisableTiming) || cudaEventCreateWithFlags(&p->ready,cudaEventDisableTiming) ||
    cudaEventCreateWithFlags(&p->finish,cudaEventDisableTiming)) return nullptr;
 return p;
}
extern "C" void release_pipe398(void* ctx){
 auto* p=(Pipe*)ctx;
 if(p){
  cudaStreamDestroy(p->reduce);cudaStreamDestroy(p->recv);
  cudaEventDestroy(p->copied);cudaEventDestroy(p->ready);cudaEventDestroy(p->finish);delete p;
 }
}
__global__ void gpu_add398(uint4* src,uint4* data,int units,int stride,int rank){
 int from=rank*units/8,to=(rank+1)*units/8;
 for(int j=from+threadIdx.x+blockIdx.x*blockDim.x;j<to;j+=blockDim.x*gridDim.x){
  uint4 v[8],out;
  #pragma unroll
  for(int r=0;r<8;r++)v[r]=r==rank?src[j]:data[stride*r+j];
  #pragma unroll
  for(int u=0;u<8;u++){
   float v1=0.f;
   #pragma unroll
   for(int r=0;r<8;r++)v1+=__bfloat162float(reinterpret_cast<__nv_bfloat16*>(v+r)[u]);
   reinterpret_cast<__nv_bfloat16*>(&out)[u]=__float2bfloat16(v1);
  }
  data[stride*8+j]=out;
 }
}
#define TRY_LNK(call) do{auto err=(call);if(err!=cudaSuccess)return int(err);}while(0)
#include "exact395.cuh"
extern "C" int paired398(void* in,void* out,void* dev,void* host,void* seq,int rank,int bytes,int stride,int workers,cudaStream_t stream,void* ctx,int chunk,int part,cudaStream_t completion,int compact,uint8_t* work){
 if(bytes<=0||bytes%64||bytes>stride||workers>32||workers<=0||rank<0||rank>=8||!ctx||chunk<65536||chunk%64)return -1;
 if (part != 0 && part != 1 && part != 2) return -2;
 if (part && (stride != 4096*10240 || bytes != (part==1 ? 1920 : 2170)*10240)) return -3;
 if (part && (!completion || completion==stream)) return -4;
 auto *h=(uint8_t*)host+HDR+(part==2 ? 1920*10240 : 0);
 if(compact!=0 && compact!=8 && compact!=24)return -9;
 if(compact&&(!work||bytes%128||chunk%128))return -8;
 auto *p=(Pipe*)ctx;
 const int extra=part==2?1920*10240:0;
 for(int j=0;j<bytes;j+=chunk){
  int len=min(chunk,bytes-j);
  const void* source=(const char*)in+j;
  if(compact) {
      auto dst=reinterpret_cast<unsigned*>(work+extra+j);
      auto extension=reinterpret_cast<unsigned*>((uint8_t*)dev+HDR+(9+rank)*stride+extra+j);
      channel395::encode<<<(len/16+255)/256,256,0,stream>>>(static_cast<const unsigned*>(source),dst,extension,len/4);
      TRY_LNK(cudaPeekAtLastError());
      source=dst;
  }
  TRY_LNK(cudaMemcpyAsync(h+rank*stride+j,source,compact?len*3/4:len,cudaMemcpyDeviceToHost,stream));
  TRY_LNK(cudaEventRecord(p->copied,stream));
  TRY_LNK(cudaStreamWaitEvent(p->reduce,p->copied,0));
  unsigned begin = part==2 ? 0xc0000000u : 0x80000000u;
  handshake398<<<1,32,0,p->reduce>>>((Flags*)dev,(unsigned*)seq,rank,
                                   unsigned(len) | (unsigned(compact>>3)<<28) | (!j ? begin : 0u),workers);
  TRY_LNK(cudaPeekAtLastError());
  TRY_LNK(cudaEventRecord(p->ready,p->reduce));
  TRY_LNK(cudaStreamWaitEvent(p->recv,p->ready,0));
  if(compact&16) {
      auto rx=work+stride+extra+j;
      TRY_LNK(cudaMemcpyAsync(rx,h+8*stride+j,len*3/4,cudaMemcpyHostToDevice,p->recv));
      auto side=reinterpret_cast<const unsigned*>((uint8_t*)dev+HDR+17*stride+extra+j);
      channel395::decode<<<(len/16+255)/256,256,0,p->recv>>>(
              reinterpret_cast<const unsigned*>(rx),side,reinterpret_cast<unsigned*>((char*)out+j),len/4);
      TRY_LNK(cudaPeekAtLastError());
  } else {
      TRY_LNK(cudaMemcpyAsync((char*)out+j,h+8*stride+j,len,cudaMemcpyHostToDevice,p->recv));
  }
 }
 TRY_LNK(cudaEventRecord(p->finish,p->recv));
 TRY_LNK(cudaStreamWaitEvent(part ? completion : stream,p->finish,0));
 return cudaSuccess;
}
