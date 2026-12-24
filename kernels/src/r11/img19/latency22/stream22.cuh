// Standalone experiments. No training material or serving buffers.
// For this benchmark each graph is of one fixed shape, each mailbox has
// one writer and there are fewer than 65535 steps between explicit resets.
// Each 64-bit aligned slot contains three BF16 words and one epoch field.
// No narrowing of any BF16 data value or change to the summation order.
#pragma once
#include "pipeline8.cu"
namespace sweep22 {
using H=unsigned short;
constexpr unsigned MASK=0xffffu;
static __device__ __forceinline__ U ns(){
 U y;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(y));return y;
}
static __device__ __forceinline__ void delay(unsigned n){
 if (n>0){U t=ns();while((ns()-t)<n){__nanosleep(60);}}
}
static __device__ __forceinline__ U load(const U* p){
 U v;asm volatile("ld.relaxed.sys.global.u64 %0, [%1];":"=l"(v):"l"(p):"memory");return v;
}
static __device__ __forceinline__ void put(U* p,U value){
 asm volatile("st.relaxed.sys.global.u64 [%1], %0;"::"l"(value),"l"(p):"memory");
}
static __device__ __forceinline__ U wait_slot(const U* p,unsigned id,Word* fault){
 U t=clock64();
 for(;;){
  U v=load(p);
  if(unsigned(v>>48)==id)return v;
  if(clock64()-t>1500000000ULL){announce(fault,id);return 0;}
  __nanosleep(75);
 }
}
static __device__ __forceinline__ int column(int k){return (k/32)*96+(k&31);}
static __device__ __forceinline__ U local(const H*x,int k,int m){
 int a=column(k);
 U h=(a<m)?x[a]:0;
 if(a+32<m)h|=U(x[a+32])<<16;
 if(a+64<m)h|=U(x[a+64])<<32;
 return h;
}
static __device__ __forceinline__ void write(H*y,int k,U v,int m){
 int a=column(k);
 if(a<m)y[a]=H(v);
 if(a+32<m)y[a+32]=H(v>>16);
 if(a+64<m)y[a+64]=H(v>>32);
}
template<int N>
static __device__ __forceinline__ U sum(const U (&incoming)[N]){
 U result=0;
 #pragma unroll
 for(int z=0;z<3;z++){
   float v=0.f;
   #pragma unroll
   for(int src=0;src<N;src++){
     unsigned value=unsigned(incoming[src]>>(16*z))&MASK;
     v=__fadd_rn(v,__uint_as_float(value<<16));
   }
   unsigned short r=__bfloat16_as_ushort(__float2bfloat16_rn(v));
   result|=U(r)<<(16*z);
 }
 return result;
}
template<int N,int Style>
__global__ void inline_reduce(const H*__restrict__ x,H*__restrict__ y,Region* h,
     unsigned *seq,int rank,int m,int skew,int initial,int drain,int mult){
 const int t=threadIdx.x,i=blockIdx.x,g=gridDim.x,T=blockDim.x;
 const unsigned id=seq[i]+1;
 const U stamp=U(id)<<48;
 const int words=((m+95)/96)*2;
 const int first=(words*i/g)*16;
 const int last=(words*(i+1)/g)*16;
 const int pieces=(last-first)/16,den=leg(N,mult,N);
 const int lo=first+(pieces*leg(rank,mult,N)/den)*16;
 const int hi=first+(pieces*leg(rank+1,mult,N)/den)*16;
 U *sources=(U*)h->inputs[0];
 U *own=sources+rank*(WIDTH/8);
 U* target=(U*)h->output;
 __syncthreads();
 if(!t){seq[i]=id;delay(i*skew);}
 __syncthreads();
 for(int k=first+t;k<last-hi+lo;k+=T){
   int slot=(k<lo?k:k+hi-lo);
   put(own+slot,local(x,slot,m)|stamp);
 }
 __syncthreads();
 if(initial&&t==0)delay(initial);
 if constexpr(Style&1){
   if(t<N&&t!=rank)wait_slot(sources+t*(WIDTH/8)+hi-1,id,h->fault+rank);
 }
 __syncthreads();
 for(int k=lo+t;k<hi;k+=T){
   U packets[N];unsigned again=0;
   #pragma unroll
   for(int r=0;r<N;r++){
     if(r==rank)packets[r]=local(x,k,m);
     else{
       auto v=load(sources+r*(WIDTH/8)+k);
       packets[r]=v;
       if(unsigned(v>>48)!=id)again|=1u<<r;
     }
   }
   U begin=clock64();
   while(again){
      if(clock64()-begin>1500000000ULL){announce(h->fault+rank,id);break;}
      __nanosleep(64);
      #pragma unroll
      for(int r=0;r<N;r++){
         if(again&(1u<<r)){
             U v=load(sources+r*(WIDTH/8)+k);
             packets[r]=v;
             if(unsigned(v>>48)==id)again&=~(1u<<r);
         }
      }
   }
   U v=sum<N>(packets);
   put(target+k,v|stamp);
   write(y,k,v,m);
 }
 __syncthreads();
 if(drain&&t==0)delay(drain);
 if constexpr(Style&2){
   if(t<N&&t!=rank){
      int until=first+(pieces*leg(t+1,mult,N)/den)*16;
      wait_slot(target+until-1,id,h->fault+rank);
   }
 }
 __syncthreads();
 for(int k=first+t;k<last-hi+lo;k+=T){
   int slot=(k<lo?k:k+hi-lo);
   U v=wait_slot(target+slot,id,h->fault+rank);
   write(y,slot,v,m);
 }
}
struct Strategy {int key,tiles,threads,style,skew,initial,drain,weight;};
static inline Plan baseline(int n,int m){
 if(n==2)return Plan{2,0,4,1,256,41,2};
 switch(m){
 case 4:return Plan{8,0,3,4700,256,44,1};
 case 5:return Plan{8,0,4,4700,256,44,2};
 case 6:return Plan{8,0,6,1,256,41,2};
 case 7:return Plan{8,0,8,1,256,41,1};
 default:return Plan{8,0,8,1,256,41,2};
 }
}
template<int N>static inline int run(Strategy cfg,const void* x,void* out,Region*h,void*host,
       unsigned* state,int rank,int rows,cudaStream_t stream){
 if(rows<4||rows>8||rank<0||rank>=N)return -1;
 if(!cfg.key)return advance(x,out,h,host,state,rank,rows*10240,stream,baseline(N,rows),nullptr);
 if(cfg.tiles<1||cfg.tiles>16||cfg.threads<64||cfg.threads>512||cfg.weight<1||cfg.weight>2)return -2;
 #define LAUNCH(S) case S:inline_reduce<N,S><<<cfg.tiles,cfg.threads,0,stream>>>((const H*)x,(H*)out,h,state,rank,rows*5120,cfg.skew,cfg.initial,cfg.drain,cfg.weight);break
 switch(cfg.style){LAUNCH(0);LAUNCH(1);LAUNCH(2);LAUNCH(3);default:return -3;}
 #undef LAUNCH
 return int(cudaPeekAtLastError());
}
}
