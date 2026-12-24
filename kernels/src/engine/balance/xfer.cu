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
__global__ void handshake(Flags* f, unsigned* seq,int rank,unsigned bytes,int n){
    int t=threadIdx.x;
    unsigned gen=(*seq)+1;
    if(!t)put(f->ready+rank,((unsigned long long)gen<<32)|bytes);
    if(t<n)await_flag(f,f->done+t,gen);
    __syncthreads();
    if(!t)*seq=gen;
}
__global__ void fence(Flags *f,unsigned* seq,int rank,int phase){
    int t=threadIdx.x;
    unsigned gen=(*seq)+1;
    if(!t)put(f->fence[phase]+rank,gen);
    if(t<8&&t!=rank)await_flag(f,f->fence[phase]+t,gen);
    __syncthreads();
    if(!t&&phase)*seq=gen;
}
extern "C" int cpu_reduce(void* in,void* out,void* dev,void* host,void* seq,int rank,int bytes,int stride,int workers,cudaStream_t stream){
    if(bytes<=0||bytes%64||bytes>stride||workers>MAX_NT||workers<=0||rank<0||rank>=8)return -1;
    auto *h=(uint8_t*)host+HDR;
    auto err=cudaMemcpyAsync(h+rank*stride,in,bytes,cudaMemcpyDeviceToHost,stream);
    if(err)return err;
    handshake<<<1,32,0,stream>>>((Flags*)dev,(unsigned*)seq,rank,bytes|0x80000000u,workers);
    err=cudaPeekAtLastError();if(err)return err;
    return cudaMemcpyAsync(out,h+8*stride,bytes,cudaMemcpyHostToDevice,stream);
}
extern "C" int host_gather(void* in,void* out,void* dev,void* host,void* seq,int rank,int bytes,int stride,int workers,cudaStream_t stream){
    if(bytes<=0||bytes>stride||rank<0||rank>=8)return -1;
    auto *h=(uint8_t*)host+HDR;
    auto err=cudaMemcpyAsync(h+rank*bytes,in,bytes,cudaMemcpyDeviceToHost,stream);
    if(err)return err;
    fence<<<1,32,0,stream>>>((Flags*)dev,(unsigned*)seq,rank,0);
    err=cudaMemcpyAsync(out,h,bytes*8,cudaMemcpyHostToDevice,stream);
    if(err)return err;
    fence<<<1,32,0,stream>>>((Flags*)dev,(unsigned*)seq,rank,1);
    return cudaPeekAtLastError();
}
// The sender stream only writes host pages. Two non-blocking streams overlap
// a slice's fixed-order reduction and H2D with later D2H transfers.
struct Pipe {
 cudaStream_t reduce,recv;
 cudaEvent_t copied,ready,finish;
};
extern "C" void* create_pipe(){
 Pipe *p=new Pipe();
 if(cudaStreamCreateWithFlags(&p->reduce,cudaStreamNonBlocking) || cudaStreamCreateWithFlags(&p->recv,cudaStreamNonBlocking) ||
    cudaEventCreateWithFlags(&p->copied,cudaEventDisableTiming) || cudaEventCreateWithFlags(&p->ready,cudaEventDisableTiming) ||
    cudaEventCreateWithFlags(&p->finish,cudaEventDisableTiming)) return nullptr;
 return p;
}
extern "C" void release_pipe(void* ctx){
 auto* p=(Pipe*)ctx;
 if(p){
  cudaStreamDestroy(p->reduce);cudaStreamDestroy(p->recv);
  cudaEventDestroy(p->copied);cudaEventDestroy(p->ready);cudaEventDestroy(p->finish);delete p;
 }
}
__global__ void gpu_add(uint4* src,uint4* data,int units,int stride,int rank){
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
extern "C" int pipeline(void* in,void* out,void* dev,void* host,void* seq,int rank,int bytes,int stride,int workers,cudaStream_t stream,void* ctx,int chunk,int gpu){
 if(bytes<=0||bytes%64||bytes>stride||workers>32||workers<=0||rank<0||rank>=8||!ctx||chunk<65536||chunk%64)return -1;
 auto *h=(uint8_t*)host+HDR;
 auto *p=(Pipe*)ctx;
 for(int j=0;j<bytes;j+=chunk){
  int len=min(chunk,bytes-j);
  TRY_LNK(cudaMemcpyAsync(h+rank*stride+j,(char*)in+j,len,cudaMemcpyDeviceToHost,stream));
  TRY_LNK(cudaEventRecord(p->copied,stream));
  TRY_LNK(cudaStreamWaitEvent(p->reduce,p->copied,0));
  if(gpu==1){
   fence<<<1,32,0,p->reduce>>>((Flags*)dev,(unsigned*)seq,rank,0);
   gpu_add<<<workers,256,0,p->reduce>>>((uint4*)((char*)in+j),(uint4*)((char*)dev+HDR+j),len/16,stride/16,rank);
   fence<<<1,32,0,p->reduce>>>((Flags*)dev,(unsigned*)seq,rank,1);
  }else{
   handshake<<<1,32,0,p->reduce>>>((Flags*)dev,(unsigned*)seq,rank,len|(!j?0x80000000u:0),workers);
  }
  TRY_LNK(cudaPeekAtLastError());
  TRY_LNK(cudaEventRecord(p->ready,p->reduce));
  TRY_LNK(cudaStreamWaitEvent(p->recv,p->ready,0));
  TRY_LNK(cudaMemcpyAsync((char*)out+j,h+(gpu==2?9:8)*stride+j,len,cudaMemcpyHostToDevice,p->recv));
 }
 TRY_LNK(cudaEventRecord(p->finish,p->recv));
 TRY_LNK(cudaStreamWaitEvent(stream,p->finish,0));
 return cudaSuccess;
}
__global__ void tiny_ag(const uint4* __restrict__ src,uint4* __restrict__ out,Flags* f,unsigned* seq,int rank,int nu,int stride){
 int t=threadIdx.x;unsigned gen=*seq+1;int parity=gen&1;
 uint4 *mem=(uint4*)((uint8_t*)f+HDR)+parity*8*stride;
 for(int j=t;j<nu;j+=blockDim.x)mem[j+rank*stride]=src[j];
 __threadfence_system();__syncthreads();
 if(!t)put(f->fence[parity]+rank,gen);
 if(t<8&&t!=rank)await_flag(f,f->fence[parity]+t,gen);
 __syncthreads();
 for(int j=t;j<nu*8;j+=blockDim.x){
  int who=j/nu,z=j%nu;
  out[j]=who==rank?src[z]:mem[who*stride+z];
 }
 if(!t)*seq=gen;
}
extern "C" int small_gather(void* in,void* out,void* dev,void* host,void* seq,int rank,int bytes,int stride,int workers,cudaStream_t stream){
 if(bytes%16||bytes>stride||stride%16||bytes<=0||rank<0||rank>=8)return -1;
 int nt=bytes<=512?256:bytes<=1024?512:1024;
 tiny_ag<<<1,nt,0,stream>>>((uint4*)in,(uint4*)out,(Flags*)dev,(unsigned*)seq,rank,bytes/16,stride/16);
 return cudaPeekAtLastError();
}
template<bool dma,bool host>
__global__ __launch_bounds__(1024,1) void fused_ar(const uint4* input,uint4* output,Flags* f,unsigned* seq,int rank,int nu,int stride,int workers){
 const int t=threadIdx.x;
 unsigned g=*seq+1;
 uint4* mem=(uint4*)((uint8_t*)f+HDR);
 // A new write to the result area cannot begin before all prior readers have
 // published their next inputs. The input slot is freed by the result fence.
 auto dest=mem+8*stride;
 if(!dma){
  for(int j=t;j<nu;j+=blockDim.x)mem[j+rank*stride]=input[j];
  __threadfence_system();
  __syncthreads();
 }
 if(host){
  if(!t)put(f->ready+rank,((unsigned long long)g<<32)|0x80000000u|(nu*16));
  if(t<workers)await_flag(f,f->done+t,g);
  __syncthreads();
 }else{
  if(!t)put(f->fence[0]+rank,g);
  if(t<8&&t!=rank)await_flag(f,f->fence[0]+t,g);
  __syncthreads();
  int left=rank*nu/8,right=(rank+1)*nu/8;
  for(int j=left+t;j<right;j+=blockDim.x){
   uint4 v[8],out;
   #pragma unroll
   for(int r=0;r<8;r++)v[r]=r==rank?input[j]:mem[r*stride+j];
   #pragma unroll
   for(int u=0;u<8;u++){
    float val=0.f;
    #pragma unroll
    for(int r=0;r<8;r++)val+=__bfloat162float(reinterpret_cast<__nv_bfloat16*>(v+r)[u]);
    reinterpret_cast<__nv_bfloat16*>(&out)[u]=__float2bfloat16(val);
   }
   dest[j]=out;
  }
  __threadfence_system();__syncthreads();
  if(!t)put(f->fence[1]+rank,g);
  if(t<8&&t!=rank)await_flag(f,f->fence[1]+t,g);
  __syncthreads();
 }
 for(int j=t;j<nu;j+=blockDim.x)output[j]=dest[j];
 if(!t)*seq=g;
}
extern "C" int fused_op(void* in,void* out,void* dev,void* host,void* seq,int rank,int bytes,int stride,int workers,cudaStream_t stream,int mode,int leader,int threads){
 if(!bytes||bytes%64||bytes>stride||stride%16||workers>32||workers<1||rank<0||rank>=8)return -1;
 auto *h=(uint8_t*)host+HDR;
 if(mode==7||mode==9)TRY_LNK(cudaMemcpyAsync(h+rank*stride,in,bytes,cudaMemcpyDeviceToHost,stream));
 #define FIRE(D,C) fused_ar<D,C><<<1,threads,0,stream>>>((uint4*)in,(uint4*)out,(Flags*)dev,(unsigned*)seq,rank,bytes/16,stride/16,leader?1:workers)
 if(mode==6)FIRE(false,true);
 else if(mode==7)FIRE(true,true);
 else if(mode==8)FIRE(false,false);
 else if(mode==9)FIRE(true,false);
 else return -1;
 #undef FIRE
 return cudaPeekAtLastError();
}
// Append to xfer.cu. This exchange uses the same dedicated gather buffer
// and stream ordering as host_gather. Zero padding is never read by a rank.
extern "C" int gather_by_rows(void* src,void* dst,void* dev,void* host,void* seq,int rank,int rows,int pitch,int stride,cudaStream_t stream) {
    if(rank<0||rank>=8||pitch!=6400||rows<1280||rows>4096||rows*pitch>stride)return -1;
    auto *h=(uint8_t*)host+HDR;
    int span=(rows+7)/8, first=rank*span, valid=min(span,rows-first);
    if(valid<1)return -1;
    TRY_LNK(cudaMemcpyAsync(h+rank*stride,src,rows*pitch,cudaMemcpyDeviceToHost,stream));
    fence<<<1,32,0,stream>>>((Flags*)dev,(unsigned*)seq,rank,0);
    TRY_LNK(cudaPeekAtLastError());
    for(int peer=0;peer<8;++peer) {
        TRY_LNK(cudaMemcpyAsync((char*)dst+peer*valid*pitch,
            h+peer*stride+first*pitch,valid*pitch,cudaMemcpyHostToDevice,stream));
    }
    fence<<<1,32,0,stream>>>((Flags*)dev,(unsigned*)seq,rank,1);
    return cudaPeekAtLastError();
}
