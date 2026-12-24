// Private read-only overlap test, activated only in the temporary peer worker.
// Read the same immutable projected weights on the stream which consumes
// no part of the target output. Branches use only the already selected mode.
namespace span26{
using Byte=uint8_t;
__device__ __forceinline__ unsigned retrieve(const Byte*ptr){
  unsigned a,b,c,d;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(a),"=r"(b),"=r"(c),"=r"(d):"l"(ptr):"memory");
  return a^b^c^d;
}
template<bool First>
__global__ void transfer(const Byte*qb,const Byte*oa,const Byte*ob,const int*active,const int*request,int rows){
  if(!(*active&1))return;
  const int flags=*request;
  const bool moved=(flags&64)!=0;
  if(First&&!moved)return;
  const int step=gridDim.x*blockDim.x*16;
  int cursor=(blockIdx.x*blockDim.x+threadIdx.x)*16;
  unsigned witness=0;
  constexpr int second=1280*4096;
  constexpr int first_output=1024*4096;
  constexpr int second_output=1024*5120;
  const bool with_a=moved?(First?(rows>=6):(rows<=5)):(!First&&rows!=5);
  if constexpr(First){
    #pragma unroll 1
    while(cursor<second){witness^=retrieve(qb+cursor);cursor+=step;}
    cursor-=second;
  }
  if(with_a){
    #pragma unroll 1
    while(cursor<first_output){witness^=retrieve(oa+cursor);cursor+=step;}
    cursor-=first_output;
  }
  if constexpr(!First){
    #pragma unroll 1
    while(cursor<second_output){witness^=retrieve(ob+cursor);cursor+=step;}
  }
  __shared__ volatile unsigned keep[256];
  keep[threadIdx.x]=witness;
}
}
extern "C" int projections26(const uint8_t*q,const uint8_t*a,const uint8_t*b,const int*active,const int*request,int rows,cudaStream_t stream){
  if(!q||!a||!b||!active||!request||rows<4||rows>8||((uintptr_t(q)|uintptr_t(a)|uintptr_t(b))&127u))return -18;
  int first=rows==4?112:rows==5?32:64;
  span26::transfer<true><<<first,256,0,stream>>>(q,a,b,active,request,rows);
  int rc=int(cudaPeekAtLastError());
  if(rc)return rc;
  span26::transfer<false><<<48,256,0,stream>>>(q,a,b,active,request,rows);
  return int(cudaPeekAtLastError());
}
