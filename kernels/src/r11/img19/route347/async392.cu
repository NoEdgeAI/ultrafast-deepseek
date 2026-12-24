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
__global__ void handshake392(Flags* f, unsigned* seq,int rank,unsigned bytes,int n){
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
extern "C" void* create_pipe392(){
 Pipe *p=new Pipe();
 if(cudaStreamCreateWithFlags(&p->reduce,cudaStreamNonBlocking) || cudaStreamCreateWithFlags(&p->recv,cudaStreamNonBlocking) ||
    cudaEventCreateWithFlags(&p->copied,cudaEventDisableTiming) || cudaEventCreateWithFlags(&p->ready,cudaEventDisableTiming) ||
    cudaEventCreateWithFlags(&p->finish,cudaEventDisableTiming)) return nullptr;
 return p;
}
extern "C" void release_pipe392(void* ctx){
 auto* p=(Pipe*)ctx;
 if(p){
  cudaStreamDestroy(p->reduce);cudaStreamDestroy(p->recv);
  cudaEventDestroy(p->copied);cudaEventDestroy(p->ready);cudaEventDestroy(p->finish);delete p;
 }
}
__global__ void gpu_add392(uint4* src,uint4* data,int units,int stride,int rank){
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
#define TRY_LNK(call) do{auto err=(call);if(int(err)!=0)return int(err);}while(0)
#include <cuda.h>

// A single in-flight descriptor per generation. GPU D2H, CPU reduction
// and GPU H2D proceed in order on three independent streams.
extern "C" int exchange392(void* in,void* out,void* dev,void* host,int rank,int bytes,int stride,
                     cudaStream_t s,void* ctx,int chunk,int part,cudaStream_t complete) {
    if (!in||!out||!dev||!host||!ctx||rank<0||rank>=8||stride!=4096*10240||
        bytes<=0||bytes%128||bytes>stride||chunk<65536||chunk%128||part<0||part>2)return -1;
    int skip=(part==2?1920*10240:0);
    if (part && (!complete||complete==s||bytes!=(part==2?2170:1920)*10240))return -2;
    auto* v=static_cast<Pipe*>(ctx);
    auto* addr=static_cast<char*>(host)+HDR+skip;
    CUdeviceptr field=reinterpret_cast<CUdeviceptr>(&static_cast<Flags*>(dev)->ready[rank].value);
    for(int i=0;i<bytes;i+=chunk) {
        int size=min(chunk,bytes-i);
        TRY_LNK(cudaMemcpyAsync(addr+rank*stride+i,static_cast<char*>(in)+i,size,cudaMemcpyDeviceToHost,s));
        TRY_LNK(cudaEventRecord(v->copied,s));
        TRY_LNK(cudaStreamWaitEvent(v->reduce,v->copied,0));
        uint64_t command=(uint64_t(i+skip)<<32)|unsigned(size);
        TRY_LNK(cuStreamWriteValue64(v->reduce,field,command,0));
        TRY_LNK(cuStreamWaitValue64(v->reduce,field,0,CU_STREAM_WAIT_VALUE_EQ));
        TRY_LNK(cudaEventRecord(v->ready,v->reduce));
        TRY_LNK(cudaStreamWaitEvent(v->recv,v->ready,0));
        TRY_LNK(cudaMemcpyAsync(static_cast<char*>(out)+i,addr+8*stride+i,size,cudaMemcpyHostToDevice,v->recv));
    }
    TRY_LNK(cudaEventRecord(v->finish,v->recv));
    TRY_LNK(cudaStreamWaitEvent(part ? complete : s,v->finish,0));
    return 0;
}
