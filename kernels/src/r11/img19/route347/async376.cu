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
__global__ void handshake376(Flags* f, unsigned* seq,int rank,unsigned bytes,int n){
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
extern "C" void* create_pipe376(){
 Pipe *p=new Pipe();
 if(cudaStreamCreateWithFlags(&p->reduce,cudaStreamNonBlocking) || cudaStreamCreateWithFlags(&p->recv,cudaStreamNonBlocking) ||
    cudaEventCreateWithFlags(&p->copied,cudaEventDisableTiming) || cudaEventCreateWithFlags(&p->ready,cudaEventDisableTiming) ||
    cudaEventCreateWithFlags(&p->finish,cudaEventDisableTiming)) return nullptr;
 return p;
}
extern "C" void release_pipe376(void* ctx){
 auto* p=(Pipe*)ctx;
 if(p){
  cudaStreamDestroy(p->reduce);cudaStreamDestroy(p->recv);
  cudaEventDestroy(p->copied);cudaEventDestroy(p->ready);cudaEventDestroy(p->finish);delete p;
 }
}
__global__ void gpu_add376(uint4* src,uint4* data,int units,int stride,int rank){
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
#include "device372.cuh"
extern "C" int paired376(void* in,void* out,void* dev,void* host,void* seq,int rank,int bytes,int stride,int workers,cudaStream_t stream,void* ctx,int chunk,int part,cudaStream_t completion,int format,uint8_t* packed,uint8_t* remote){
 if(bytes<=0||bytes%64||bytes>stride||workers>32||workers<=0||rank<0||rank>=8||!ctx||chunk<65536||chunk%64)return -1;
 if (part != 0 && part != 1 && part != 2) return -2;
 if (part && (stride != 4096*10240 || bytes != (part==1 ? 1920 : 2170)*10240)) return -3;
 if (part && (!completion || completion==stream)) return -4;
 auto *h=(uint8_t*)host+HDR+(part==2 ? 1920*10240 : 0);
 if (!packed||!remote||chunk%128||bytes%128||(format!=0 && format!=32 && format!=64))return -5;
 auto *p=(Pipe*)ctx;
 int extra=part==2 ? 1920*10240 : 0;
 packed+=extra;
 remote+=extra;
 for(int j=0;j<bytes;j+=chunk){
  int len=min(chunk,bytes-j);
  const int words=len/2;
  const int size=format ? words+words*4/format : len;
  auto input=(const unsigned*)((uint8_t*)in+j);
  if (format==32)scale372::encode<32><<<(words+511)/512,256,0,stream>>>(input,packed+j,words);
  if (format==64)scale372::encode<64><<<(words+511)/512,256,0,stream>>>(input,packed+j,words);
  const void* tx=format ? (void*)(packed+j) : (void*)input;
  TRY_LNK(cudaMemcpyAsync(h+rank*stride+j,tx,size,cudaMemcpyDeviceToHost,stream));
  TRY_LNK(cudaEventRecord(p->copied,stream));
  TRY_LNK(cudaStreamWaitEvent(p->reduce,p->copied,0));
  unsigned begin = part==2 ? 0xc0000000u : 0x80000000u;
  handshake376<<<1,32,0,p->reduce>>>((Flags*)dev,(unsigned*)seq,rank,
                                   unsigned(len) | (unsigned(format/32)<<28) | (!j ? begin : 0u),workers);
  TRY_LNK(cudaPeekAtLastError());
  TRY_LNK(cudaEventRecord(p->ready,p->reduce));
  TRY_LNK(cudaStreamWaitEvent(p->recv,p->ready,0));
  auto output=(__nv_bfloat162*)((uint8_t*)out+j);
  void* rx=format ? (void*)(remote+j) : (void*)output;
  TRY_LNK(cudaMemcpyAsync(rx,h+8*stride+j,size,cudaMemcpyHostToDevice,p->recv));
  if (format==32)scale372::restore<32><<<(words+511)/512,256,0,p->recv>>>(remote+j,output,words);
  if (format==64)scale372::restore<64><<<(words+511)/512,256,0,p->recv>>>(remote+j,output,words);
  TRY_LNK(cudaPeekAtLastError());
 }
 TRY_LNK(cudaEventRecord(p->finish,p->recv));
 TRY_LNK(cudaStreamWaitEvent(part ? completion : stream,p->finish,0));
 return cudaSuccess;
}
