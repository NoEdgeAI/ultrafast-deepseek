#pragma once
#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
namespace end22 {
using U=unsigned long long;
using half2b=__nv_bfloat162;
struct Params {
   const U* side;       // [m,1280] original shared expert results
   U* local;            // [m,1280] BF16 shared + six routed outputs
   unsigned* arrivals;  // 40 counters, zero again at end of the call
   U* epochs;           // 40 independent generation numbers
   U* data;             // 40 x m x 32-aligned packet destination
   U* spill;
   unsigned* error;
   int mode;
   int pad;
};
static_assert(sizeof(Params)==64);
__device__ __forceinline__ void store(U*p,U x){
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;"::"l"(p),"l"(x):"memory");
}
__device__ __forceinline__ U load(const U*p){
    U x;asm volatile("ld.global.cg.u64 %0,[%1];":"=l"(x):"l"(p):"memory");return x;
}
__device__ __forceinline__ U combine(const U*raw,const U*shared,int row,int word){
   U lane[6];U sum=0;
   #pragma unroll
   for(int k=0;k<6;k++)lane[k]=load(raw+(row*6+k)*1280+word);
   #pragma unroll
   for(int k=0;k<4;k++){
       float leaf=0.f;
       #pragma unroll
       for(int j=0;j<6;j++){
           float v=__uint_as_float(unsigned(lane[j]>>(16*k))<<16);
           leaf=__fadd_rn(leaf,v);
       }
       sum|=U(__bfloat16_as_ushort(__float2bfloat16_rn(leaf)))<<(16*k);
   }
   U side=shared[row*1280+word],merged=0;
   #pragma unroll
   for(int h=0;h<2;h++)
       reinterpret_cast<half2b*>(&merged)[h]=__hadd2(reinterpret_cast<half2b*>(&side)[h],reinterpret_cast<half2b*>(&sum)[h]);
   return merged;
}
__device__ __forceinline__ void packed(U*cell,U*spare,U raw,U step){
    U tag=U((step-1)%127+1)<<56;
    U content=tag;bool escape=false;
    #pragma unroll
    for(int j=0;j<4;++j){
       unsigned v=(raw>>(16*j))&65535u,e=(v>>7)&255u;
       unsigned exponent=e==0?63u:e-96;
       escape|=exponent>63u||e==159;
       unsigned word=(v&127u)|((v&32768u)>>2)|((exponent&63u)<<7);
       content|=U(word)<<(14*j);
    }
    if(escape){
        store(spare,(step<<8)|(raw>>56));
        content=tag|(1ull<<63)|(raw&0x00ffffffffffffffULL);
    }
    store(cell,content);
}
__device__ __forceinline__ void finalize(Params p,const U*raw,int m,int experts,int col){
   // ALL CTA members have returned from the normal write_result here.
   // A CTA release follows their stores. The last arrival has acquired
   // every prior writer via the read-modify-write chain on this column.
   const int t=threadIdx.x;
   __shared__ unsigned combine_now;
   __shared__ U current;
   __syncthreads();
   if(t==0){
      cuda::atomic_ref<unsigned,cuda::thread_scope_device> ready(p.arrivals[col]);
      unsigned old=ready.fetch_add(1u,cuda::memory_order_acq_rel);
      if(old>=experts){atomicExch(p.error,1);combine_now=0;}
      else if(old+1==experts){
           U gen=p.epochs[col]+1;
           if(gen>=(1ull<<56))atomicExch(p.error,2);
           current=gen;p.epochs[col]=gen;
           ready.store(0u,cuda::memory_order_release);
           combine_now=1;
      }else combine_now=0;
   }
   __syncthreads();
   if(!combine_now)return;
   U seq=current;
   for(int j=t;j<32*m;j+=blockDim.x){
       int row=j/32,word=col*32+j%32;
       U a=combine(raw,p.side,row,word);
       p.local[row*1280+word]=a;
       int k=col*32*m+j;
       if(p.mode==4){
           // p.data is a GPU-resident table of 8 explicit addresses.
           int dst=col&7;
           if(dst!=p.pad){
              int offset=(col>>3)*m*32+j;
              U*remote=reinterpret_cast<U*>(p.data[dst])+p.pad*2560+offset;
              packed(remote,remote+1280,a,seq);
           }
       }else if(p.mode==2)packed(p.data+k,p.spill+k,a,seq);
       else if(p.mode==3)store(p.data+k,a);
   }
}
}

