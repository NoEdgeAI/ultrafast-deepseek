#pragma once
// Simultaneous XOR partner schedule on rank-local 4K-128K transfers.
// Each lane writes only to one other card at each stage. Until every
// raw value for an output has arrived there is NO cross-rank arithmetic.
// Then sum in original physical rank order following the same BF16 path.
// One fixed-width launch sequence, distinct storage for six stages.
#include "mail22.cuh"
namespace pass36 {
using direct22::View;
using ticket22::write;
using ticket22::poll;
using ticket22::decoded;
using ticket22::fsum;
using ticket22::stamp;
using sweep22::put;
constexpr int B=8192;
static_assert(WIDTH==B*2*sizeof(U));
__device__ __forceinline__ U *slot(Region*p,int s,int off){return reinterpret_cast<U*>(p->inputs[s])+off;}
__device__ __forceinline__ void move(U*from,U*to,unsigned id,U step,Word*err){
   U v=poll(from,id,err);
   if(v&ticket22::FLAG){
      U x=decoded(v,from+B,step,err);
      put(to+B,(step<<8)|(x>>56));
   }
   put(to,v);
}
template<int F>__device__ __forceinline__ int perm(int i){
  if constexpr(F==1)return ((i&1)<<2)|(i&2)|((i&4)>>2);
  if constexpr(F==2)return ((i&1)<<1)|((i&2)>>1)|(i&4);
  return i;
}
// Source differs from this owner first at the largest completed step.
__device__ __forceinline__ int position(int at,int dest,int source){
   return ((dest>>(at+1))<<at)|(source&((1<<at)-1));
}
template<int S,int Order>
__device__ __forceinline__ void transfer(const U* x,View view,int rank,int lane,int w,int a,int b,U step,unsigned id,Word*err){
    Region*mine=view.p[rank],*other=view.p[perm<Order>(lane^(1<<S))];
    constexpr int mask=(1<<S)-1;
    int size=b-a;
    for(int t=threadIdx.x;t<4*size;t+=blockDim.x){
        int j=t/size,idx=t-j*size+a;
        int src=(lane&~mask)|(j&mask);
        int dest=((j>>S)<<(S+1))|((lane^(1<<S))&((2<<S)-1));
        U*q=slot(other,S,j*w+idx);
        if(src==lane)write(q,q+B,x[dest*w+idx],stamp(id),step);
        else{
            int e=31-__clz(src^lane);
            U*f=slot(mine,e,position(e,dest,src)*w+idx);
            move(f,q,id,step,err);
        }
    }
    __syncthreads();
}
template<int S,int Order>__device__ __forceinline__ void spread(U*y,View view,int rank,int lane,int w,int a,int b,U step,unsigned id,Word*err){
    // Outputs with the owner's low S bits but all choices of high bits.
    const int size=b-a;
    for(int t=threadIdx.x;t<(4>>S)*size;t+=blockDim.x){
        int j=t/size,k=t-j*size+a;
        int origin=(j<<(S+1))|((lane^(1<<S))&((2<<S)-1));
        U*f=slot(view.p[rank],S+3,j*w+k);
        U v=poll(f,id,err);
        y[origin*w+k]=decoded(v,f+B,step,err);
    }
    if constexpr(S>0){
        __syncthreads();
        Region*other=view.p[perm<Order>(lane^(1<<(S-1)))];
        for(int t=threadIdx.x;t<(8>>S)*size;t+=blockDim.x){
           int j=t/size,k=t-j*size+a;
           int source=(j<<S)|(lane&((1<<S)-1));
           U*p=slot(other,S+2,j*w+k);
           write(p,p+B,y[source*w+k],stamp(id),step);
        }
        __syncthreads();
    }
}
template<int F>
__global__ void stages(const U* __restrict__ x,U* __restrict__ y,View view,unsigned*q,int r,int n,int wait,Word*err){
   U*seq=(U*)q;
   int i=blockIdx.x,t=threadIdx.x,g=gridDim.x;
   int lane=perm<F>(r);
   U epoch=seq[i]+1;
   if(epoch>=(1ULL<<56)){if(!t)announce(err,epoch);return;}
   unsigned id=unsigned((epoch-1)%127)+1;
   int width=n/8,begin=(width/16*i/g)*16,end=(width/16*(i+1)/g)*16;
   __syncthreads();
   if(!t){seq[i]=epoch;if(wait)sweep22::delay(i*wait);}
   __syncthreads();
   transfer<0,F>(x,view,r,lane,width,begin,end,epoch,id,err);
   transfer<1,F>(x,view,r,lane,width,begin,end,epoch,id,err);
   transfer<2,F>(x,view,r,lane,width,begin,end,epoch,id,err);
   Region*mine=view.p[r],*other=view.p[perm<F>(lane^4)];
   for(int k=begin+t;k<end;k+=blockDim.x){
       U parts[8];
       #pragma unroll
       for(int j=0;j<8;j++){
          if(j==r)parts[j]=x[lane*width+k];
          else{
             int src=perm<F>(j),e=31-__clz(src^lane);
             U*f=slot(mine,e,position(e,lane,src)*width+k);
             parts[j]=decoded(poll(f,id,err),f+B,epoch,err);
          }
       }
       U sum=fsum<8>(parts);
       y[lane*width+k]=sum;
       U*p=slot(other,5,k);
       write(p,p+B,sum,stamp(id),epoch);
   }
   __syncthreads();
   spread<2,F>(y,view,r,lane,width,begin,end,epoch,id,err);
   spread<1,F>(y,view,r,lane,width,begin,end,epoch,id,err);
   spread<0,F>(y,view,r,lane,width,begin,end,epoch,id,err);
}
template<int N>inline int go(sweep22::Strategy c,const void*x,void*y,Region*h,void*host,View view,unsigned*q,int rank,int m,cudaStream_t st){
 if(!c.key)return sweep22::run<N>(c,x,y,h,host,q,rank,m,st);
 if(N!=8||m<4||m>8||rank<0||rank>=8||c.tiles<1||c.tiles>16||c.threads>1024||c.threads<64)return -71;
 #define SEND(T) stages<T><<<c.tiles,c.threads,0,st>>>((const U*)x,(U*)y,view,q,rank,m*1280,c.skew,h->fault+rank)
 switch(c.style){
   case 0:SEND(0);break;
   case 1:SEND(1);break;
   case 2:SEND(2);break;
   default:return -72;
 }
 #undef SEND
 return int(cudaPeekAtLastError());
}
}
