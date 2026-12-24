#pragma once
#include "mail22.cuh"
namespace order37{
using direct22::View;
using namespace ticket22;
__device__ __forceinline__ int index(int i,int r,int mask){
   int j=mask?((i&4)>>2)|(i&2)|((i&1)<<2):i;
   return j^r;
}
template<int STYLE>__global__ void ordered(const U*__restrict__ x,U*__restrict__ y,View v,Region*h,unsigned*q,int r,int n,int flip,int pause){
   int i=blockIdx.x,t=threadIdx.x,T=blockDim.x,g=gridDim.x;
   U* seq=(U*)q;
   U step=seq[i]+1;
   if(step>=(1ULL<<56)){if(t==0)announce(h->fault+r,step);return;}
   unsigned id=unsigned((step-1)%127)+1;U tag=stamp(id);
   Word*error=h->fault+r;
   int w=n/8,a=(w/16*i/g)*16,b=(w/16*(i+1)/g)*16;
   int portion=b-a;
   U*input=(U*)h->inputs[0],*spill=(U*)h[1].inputs[0];
   Region*mine=v.p[r];
   U*out=(U*)h->output,*out2=(U*)h[1].output;
   __syncthreads();
   if(!t){seq[i]=step;if(pause)sweep22::delay(i*pause);}
   __syncthreads();
   // An owner only ever expects one contribution from each of its sources.
   if constexpr(STYLE&1){
      for(int j=1;j<8;j++){
         int dst=index(j,r,flip);
         U*buf=(U*)v.p[dst]->inputs[r];
         for(int k=a+t;k<b;k+=T)write(buf+k,buf+8192+k,x[dst*w+k],tag,step);
         __syncthreads();
      }
   }else{
      for(int k=t;k<7*portion;k+=T){
         int p=k/portion,d=p+(p>=r);
         int z=d*w+(k-p*portion)+a;
         write(input+z+r*(WIDTH/8),spill+z+r*(WIDTH/8),x[z],tag,step);
      }
      __syncthreads();
   }
   for(int k=a+t;k<b;k+=T){
      U parts[8];int z=r*w+k;
      unsigned flags=0;
      #pragma unroll
      for(int j=0;j<8;j++){
          if(j==r){parts[j]=x[z];continue;}
          const U*src=(STYLE&1)?((U*)mine->inputs[j]+k):input+j*(WIDTH/8)+z;
          parts[j]=sweep22::load(src);
          flags|=(!fresh(parts[j],id))<<j;
      }
      U base=clock64();
      while(flags){
         if(clock64()-base>1500000000ULL){announce(error,step);return;}
         __nanosleep(55);
         #pragma unroll
         for(int j=0;j<8;j++)if(flags&(1<<j)){
            const U*src=(STYLE&1)?((U*)mine->inputs[j]+k):input+j*(WIDTH/8)+z;
            parts[j]=sweep22::load(src);if(fresh(parts[j],id))flags&=~(1<<j);
         }
      }
      #pragma unroll
      for(int j=0;j<8;j++)if(j!=r){
         const U*source=(STYLE&1)?((U*)mine->inputs[j]+8192+k):spill+j*(WIDTH/8)+z;
         parts[j]=decoded(parts[j],source,step,error);
      }
      U sum=fsum<8>(parts);y[z]=sum;
      if constexpr(!(STYLE&2))write(out+z,out2+z,sum,tag,step);
   }
   __syncthreads();
   if constexpr(STYLE&2){
      for(int j=1;j<8;j++){
          int dst=index(j,r,flip);
          U*buf=(U*)v.p[dst]->inputs[r]+2048;
          for(int k=a+t;k<b;k+=T)write(buf+k,buf+8192+k,y[r*w+k],tag,step);
          __syncthreads();
      }
   }
   for(int k=t;k<7*portion;k+=T){
      int p=k/portion,src=p+(p>=r);
      int local=(k-p*portion)+a,z=src*w+local;
      U*base=(U*)mine->inputs[src]+2048+local;
      U v=poll((STYLE&2)?base:out+z,id,error);
      y[z]=decoded(v,(STYLE&2)?base+8192:out2+z,step,error);
   }
}
template<int N>inline int go(sweep22::Strategy c,const void*x,void*y,Region*h,void*host,View view,unsigned*q,int rank,int m,cudaStream_t st){
 if(!c.key)return sweep22::run<N>(c,x,y,h,host,q,rank,m,st);
 if(N!=8||m<4||m>8||rank<0||rank>=8||c.tiles<1||c.tiles>16||c.threads>512||c.threads<64)return -71;
 #define SEND(T) ordered<T><<<c.tiles,c.threads,0,st>>>((const U*)x,(U*)y,view,h,q,rank,m*1280,c.weight-1,c.skew)
 switch(c.style){
   case 0:SEND(0);break;
   case 1:SEND(1);break;
   case 2:SEND(2);break;
   case 3:SEND(3);break;
   default:return -72;
 }
 #undef SEND
 return int(cudaPeekAtLastError());
}
}
