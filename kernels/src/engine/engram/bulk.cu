#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace transfer {
struct alignas(128) Flag {uint32_t signal; uint32_t pad[31];};
struct alignas(4096) State {Flag barrier[2][2][8];};
__global__ void exchange(State *state, unsigned *seq,int rank,int phase){
 int t=threadIdx.x;
 uint32_t gen=*seq+1;
 Flag* flags=state->barrier[phase][gen&1];
 if(!t){
  asm volatile("st.release.sys.global.u32 [%0], %1;"::"l"(&flags[rank].signal),"r"(gen):"memory");
 }
 if(t<8 && t!=rank){
  auto start=clock64();unsigned value;
  do{
   asm volatile("ld.acquire.sys.global.u32 %0, [%1];":"=r"(value):"l"(&flags[t].signal):"memory");
   if(clock64()-start>10000000000ULL)asm volatile("trap;");
   if(value!=gen)__nanosleep(100);
  }while(value!=gen);
 }
 __syncthreads();
 if(t==0&&phase==1)*seq=gen;
}
__global__ void add(const uint4* __restrict__ self,uint4* __restrict__ base,int stride,int units,int rank){
 int from=(rank*units)/8,to=((rank+1)*units)/8;
 for(int j=from+threadIdx.x+blockIdx.x*blockDim.x;j<to;j+=blockDim.x*gridDim.x){
  uint4 a[8];
  #pragma unroll
  for(int r=0;r<8;r++)a[r]=(r==rank?self[j]:base[stride*r+j]);
  uint4 y;
  #pragma unroll
  for(int q=0;q<8;q++){
   float x=0.f;
   #pragma unroll
   for(int r=0;r<8;r++)x+=__bfloat162float(reinterpret_cast<__nv_bfloat16*>(a+r)[q]);
   reinterpret_cast<__nv_bfloat16*>(&y)[q]=__float2bfloat16(x);
  }
  base[stride*8+j]=y;
 }
}
}
extern "C" int large_ar(void* in,void* out,void* shared_mem,void* host_ptr,void* seq,int rank,int bytes,int slot,int grid,cudaStream_t stream) {
 if(bytes%16 || slot%16 ||bytes>slot||rank<0||rank>7)return 1;
 auto* base=(uint8_t*)shared_mem+4096;
 auto *hostbase=(uint8_t*)host_ptr+4096;
 auto e=cudaMemcpyAsync(hostbase+rank*slot,in,bytes,cudaMemcpyDeviceToHost,stream);
 if(e)return e;
 transfer::exchange<<<1,32,0,stream>>>((transfer::State*)shared_mem,(unsigned*)seq,rank,0);
 transfer::add<<<grid,256,0,stream>>>((uint4*)in,(uint4*)base,slot/16,bytes/16,rank);
 transfer::exchange<<<1,32,0,stream>>>((transfer::State*)shared_mem,(unsigned*)seq,rank,1);
 e=cudaPeekAtLastError();
 if(e)return e;
 return cudaMemcpyAsync(out,hostbase+8*slot,bytes,cudaMemcpyHostToDevice,stream);
}
