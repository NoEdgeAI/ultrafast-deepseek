// A separate bounded device test. Engine input data are synthetic and the
// installed K4 libraries are opened read-only. Several expert counts and
// groupings share each captured graph. All output words go to the oracle.
#include "combined.cuh"
#include "../experts22/finishmoe22.cuh"
#include <numeric>
#include <algorithm>
#include <random>
#include <string>
#include <vector>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <unistd.h>
#include <sys/mman.h>
#include <sched.h>
#include <dlfcn.h>
#include "../route80/direct105.cu"

// Each 32-word warp group belongs to exactly one rank, even when m changes.
__host__ __device__ __forceinline__ int owner142(int stripe,int mode){
   if(mode==1)return stripe&7;
   if(mode==2)return (stripe/2)&7;
   if(mode==3)return (stripe/4)&7;
   if(mode==4)return ((stripe&7)+((stripe>>3)*3))&7;
   int slot=stripe%10;
   return slot==8?0:slot==9?6:slot;
}
namespace end143 {
using end22::U;using end22::Params;using end22::combine;using end22::packed;using end22::store;
__device__ __forceinline__ void finalize(Params p,const U*raw,int m,int experts,int col,Region*h,int rank,int ownership,int pace,int lag){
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
       if(p.mode==2)packed(p.data+k,p.spill+k,a,seq);
       else if(p.mode==3)store(p.data+k,a);
   }

   // Release all input packets (including the second pass when m>4)
   // before any warp in this CTA attempts to reduce.
   __syncthreads();
   unsigned id=unsigned((seq-1)%127)+1;
   U tag=ticket22::stamp(id);
   auto*fault=h->fault+rank;
   for(int row=t/32;row<m;row+=blockDim.x/32){
       int stripe=col*m+row;
       if(owner142(stripe,ownership)!=rank)continue;
       int k=stripe*32+(t&31),addr=row*1280+col*32+(t&31);
       if(pace)sweep22::delay(pace);
       U v[8];unsigned retry=0;
       #pragma unroll
       for(int d=0;d<8;d++){
          if(d==rank){v[d]=p.local[addr];continue;}
          v[d]=sweep22::load((U*)h->inputs[d]+k);
          retry|=unsigned(!ticket22::fresh(v[d],id))<<d;
       }
       U start=clock64();
       while(retry){
          if(clock64()-start>1500000000ULL){announce(fault,seq);break;}
          __nanosleep(66);
          #pragma unroll
          for(int d=0;d<8;d++)if(retry&(1u<<d)){
             v[d]=sweep22::load((U*)h->inputs[d]+k);
             if(ticket22::fresh(v[d],id))retry&=~(1u<<d);
          }
       }
       #pragma unroll
       for(int d=0;d<8;d++)if(d!=rank)v[d]=ticket22::decoded(v[d],(U*)h[1].inputs[d]+k,seq,fault);
       U a=ticket22::fsum<8>(v);
       p.local[addr]=a;
       ticket22::write((U*)h->output+k,(U*)h[1].output+k,a,tag,seq);
   }

   __syncthreads();
   if(lag)sweep22::delay(lag);
   // In any valid shape 1 or 2 items per lane. Always check both tags,
   // then wait for the stale subset only. Never read the next sequence.
   int ids[2]; U recv[2];unsigned pending=0;
   #pragma unroll
   for(int j=0;j<2;j++){
       int row=t/32+4*j;
       int stripe=col*m+row, k=stripe*32+(t&31);
       if(row>=m||owner142(stripe,ownership)==rank){ids[j]=-1;recv[j]=0;}
       else {ids[j]=k;recv[j]=sweep22::load((U*)h->output+k);}
   }
   #pragma unroll
   for(int j=0;j<2;j++)if(ids[j]>=0&&!ticket22::fresh(recv[j],id))pending|=1u<<j;
   U wait=clock64();
   while(pending){
     if(clock64()-wait>1500000000ULL){announce(fault,seq);break;}
     __nanosleep(90);
     #pragma unroll
     for(int j=0;j<2;j++)if(pending&(1u<<j)){
        recv[j]=sweep22::load((U*)h->output+ids[j]);
        if(ticket22::fresh(recv[j],id))pending&=~(1u<<j);
     }
   }
   #pragma unroll
   for(int j=0;j<2;j++)if(ids[j]>=0)
       p.local[(t/32+4*j)*1280+col*32+(t&31)]=ticket22::decoded(recv[j],(U*)h[1].output+ids[j],seq,fault);
}

}
namespace column143 {
using U=exact105::U;
using namespace exact105;
template<int Typ>
__device__ __forceinline__ void step(const U* __restrict__ x,const uint4* __restrict__ w,
           const U* __restrict__ s,int k,float4 (&acc)[4]){
    // The final 32 K positions are structural padding. The caller verifies
    // the original compact K=320 representation and mask.
    if(k==9)return;
    uint4 d0=w[(k*2)*2560],d1=w[(k*2+1)*2560];
    U e=s[k*640];
    uint2 a=make_uint2(x[k*16],x[k*16+4]);
    uint2 b=make_uint2(x[k*16+8],x[k*16+12]);
    #pragma unroll
    for(int j=0;j<4;j++){
        int shift=(j&1)*8+(j/2)*4;
        U lo=scale((e>>shift)&15u),hi=scale((e>>(shift+16))&15u);
        acc[j]=mma(decode<Typ>(reinterpret_cast<U*>(&d0)[j],lo,hi),a,acc[j]);
        acc[j]=mma(decode<Typ>(reinterpret_cast<U*>(&d1)[j],lo,hi),b,acc[j]);
    }
}
template<int Width,int N,int Kind>
__device__ __forceinline__ void segment(const U*x,const uint4*w,const U*s,
             int lo,int hi,float4 (&out)[4],float4*tmp,bool first){
    int t=threadIdx.x;
    float4 a[4]={},b[4]={};
    #pragma unroll N
    for(int q=lo;q<hi;q++){
        if constexpr(Width==1){
            step<Kind>(x,w,s,q*2,a);
            step<Kind>(x,w,s,q*2+1,b);
        }else{
            step<Kind>(x,w,s,q*2+t/64,a);
        }
    }
    if constexpr(Width==2){
        if(t>=64){
            #pragma unroll
            for(int j=0;j<4;j++)tmp[64*j+t-64]=a[j];
        }
        __syncthreads();
        if(t<64){
            #pragma unroll
            for(int j=0;j<4;j++)b[j]=tmp[64*j+t];
        }
    }
    if(t<64){
        #pragma unroll
        for(int j=0;j<4;j++){
            float4 layer=plus(a[j],b[j]);
            out[j]=first?layer:plus(layer,out[j]);
        }
    }
    if constexpr(Width==2)__syncthreads();
}
template<int Width,int N,int Kind,int Fixed>
__global__ __launch_bounds__(64*Width,1) void project(const U* __restrict__ x,const uint4* __restrict__ w,
       const U* __restrict__ s,BF* __restrict__ out,const int* __restrict__ rows,
       const int* __restrict__ sorted,const int*__restrict__ length,int m,
       end22::Params packet,int grouping,Region*h,int rank,int ownership,int pace,int lag,WarmList list143,int prewarm,const int*enabled,int early){
    int n=*length/8;
    if(n<6||n>6*m)return;
    const int active=40*n,block=int(blockIdx.x);
    const int pivot=(4-early)*10*n;
    if(block>=active+prewarm)return;
    if(block>=pivot&&block<pivot+prewarm){
       if(enabled&&(*enabled&2))warm16(list143,7,block-pivot,prewarm,(*enabled&4)!=0);
       return;
    }
    const int logicalBlock=block-(block>=pivot?prewarm:0);
    const int stripe=logicalBlock/grouping,slot=stripe%n,col=(stripe/n)*grouping+logicalBlock%grouping;
    int ex=sorted[slot];
    if(unsigned(ex)>=384u)return;
    const int t=threadIdx.x,l=t%32,side=(t/32)&1,g=l>>2,j=l&3;
    int orig=slot*40+col,size=n*40;
    int rem=size;
    if(size>384){rem=size%384;if(rem*3<=384)rem+=384;}
    const int stepSize=(5*rem+383)/384;
    const int leading=size-rem;
    const int logical=max(0,orig-leading)*5;
    int hi=5,lo=orig<leading?0:max(0,((logical+4)/stepSize)*stepSize-logical);
    rows+=slot*8;
    const int row=rows[g];
    const int tile=col*2+side;
    const U* activations=x+(unsigned(row)<unsigned(m*6)?row:0)*160+j;
    const uint4* panel=w+ex*51200+tile*32+l;
    const U* scaleRow=s+ex*6400+tile*8+g;
    __shared__ float4 partial[Width==2?256:1];
    float4 totals[4]={};
    if constexpr(Fixed){
        if(!lo)segment<Width,5,Kind>(activations,panel,scaleRow,0,5,totals,partial,true);
        else segment<Width,N,Kind>(activations,panel,scaleRow,lo,hi,totals,partial,true);
    }else segment<Width,N,Kind>(activations,panel,scaleRow,lo,hi,totals,partial,true);
    #pragma unroll 1
    while(lo>0){
        hi=lo;lo=max(0,hi-stepSize);
        segment<Width,N,Kind>(activations,panel,scaleRow,lo,hi,totals,partial,false);
    }
    if(t<64){
        int ia=rows[j*2],ib=rows[j*2+1],begin=col*128+side*64+g;
        #pragma unroll
        for(int i=0;i<4;i++){
            auto v=totals[i];
            if(unsigned(ia)<unsigned(m*6)){
                out[ia*5120+begin+i*16]=__float2bfloat16_rn(v.x);
                out[ia*5120+begin+i*16+8]=__float2bfloat16_rn(v.z);
            }
            if(unsigned(ib)<unsigned(m*6)){
                out[ib*5120+begin+i*16]=__float2bfloat16_rn(v.y);
                out[ib*5120+begin+i*16+8]=__float2bfloat16_rn(v.w);
            }
        }
    }
    if(packet.mode)end143::finalize(packet,reinterpret_cast<const end22::U*>(out),m,n,col,h,rank,ownership,pace,lag);
}
}

namespace ffn22 {
using H=unsigned short;
constexpr int D=5120,K=320,WIDTH_W=K*D/2,WIDTH_S=K*D/32;
constexpr int WARM=2,N=9,ST=WARM*2+N;
constexpr int SCRATCH=2*1024*1024,ROUTE=448,SPACE=20<<20;
#define C22(z) do{int rc_=int(z);if(rc_){fprintf(stderr,"error %d at %d\n",rc_,__LINE__);std::exit(3);}}while(0)
inline void poll_stop(){if(!access("halt",F_OK)||!access("../stop",F_OK)||!access("../../pause",F_OK))std::exit(4);}
inline void pin(int cpu){cpu_set_t mask;CPU_ZERO(&mask);CPU_SET(cpu,&mask);if(sched_setaffinity(0,sizeof(mask),&mask))std::exit(6);}
inline float value(H x){float y;unsigned u=unsigned(x)<<16;memcpy(&y,&u,4);return y;}
inline H round16(float x){unsigned y;memcpy(&y,&x,4);return H((y+32767u+((y>>16)&1u))>>16);}
__device__ __forceinline__ unsigned hash(unsigned x){
 x=(x^(x>>16))*0x21f0aaadu;x=(x^(x>>15))*0x735a2d97u;return x^(x>>15);
}
__global__ void fill(H*x,H*s,unsigned char*w,unsigned char*sc,int e,int rows,unsigned seed){
 int i=blockIdx.x*blockDim.x+threadIdx.x,stride=gridDim.x*blockDim.x;
 for(int j=i;j<e*WIDTH_W;j+=stride)w[j]=j%WIDTH_W>=18*WIDTH_W/20?0:(unsigned char)hash(j+seed);
 for(int j=i;j<e*WIDTH_S;j+=stride)sc[j]=121+hash(j*9337+seed)%6;
 for(int j=i;j<ST*rows*6*K;j+=stride){
    unsigned v=hash(j*47981+seed);
    x[j]=(j%K<288&&(v&7))?H((v&0x8070)|((110+((v>>16)%16))<<7)):0;
 }
 for(int j=i;j<ST*rows*D;j+=stride){
    unsigned v=hash(j*88193+seed);
    s[j]=(v%13)?H((v&0x807f)|((110+((v>>8)%19))<<7)):0;
    if((seed&1u)&&(j%41)==9)s[j]=H((v&0x807f)|(159u<<7));
    if((seed&1u)&&(j%127)==3)s[j]=H((v&0x807f)|(203u<<7));
 }
}
__global__ void verify(const H*raw,const H*base,const H*y,const H*expected,int words,unsigned*bad){
 unsigned errors=0;
 for(int j=threadIdx.x+blockIdx.x*blockDim.x;j<words*6;j+=blockDim.x*gridDim.x){
    errors+=raw[j]!=base[j];if(j<words)errors+=y[j]!=expected[j];
 }
 if(errors)atomicAdd(bad,errors);
}
__global__ void time_at(U*t){*t=sweep22::ns();}
__global__ void skew22(int n){sweep22::delay(n);}
__device__ __forceinline__ int pos(int k,int m){int tile=k/(32*m);return ((k/32)-tile*m)*1280+tile*32+(k&31);}

template<int B>
__global__ void take142(const U*__restrict__ local,U*__restrict__ out,Region*h,U*seq,
        int rank,int m,int bands,WarmList table,const int*active,int mode,int ownership,int gap,int reverse){
  const int i=blockIdx.x,t=threadIdx.x;
  if(i>=bands){if(active&&(*active&2))warm16(table,mode,i-bands,gridDim.x-bands,(*active&4)!=0);return;}
  U step=seq[i]+1;unsigned id=(step-1)%127+1;
  int base=(40*m*i/bands)*32,end=(40*m*(i+1)/bands)*32;
  auto*fault=h->fault+rank;
  __syncthreads();
  if(!t){seq[i]=step;if(gap)sweep22::delay(gap*i);}
  __syncthreads();
  int n=(end-base+255)>>8;
  #pragma unroll 1
  for(int j=0;j<n;j+=B){
      int kk[B];U val[B];unsigned pending=0;
      #pragma unroll
      for(int a=0;a<B;a++){
         int r=j+a;
         int k=base+(reverse?n-1-r:r)*256+t;
         if(r>=n||k>=end){kk[a]=-1;val[a]=0;continue;}
         bool mine=owner142(k>>5,ownership)==rank;
         if(mine){out[pos(k,m)]=local[pos(k,m)];kk[a]=-1;val[a]=0;}
         else {kk[a]=k;val[a]=sweep22::load((U*)h->output+k);}
      }
      #pragma unroll
      for(int a=0;a<B;a++)if(kk[a]>=0&&!ticket22::fresh(val[a],id))pending|=1u<<a;
      U start=clock64();
      while(pending){
         if(clock64()-start>1500000000ULL){announce(fault,step);break;}
         __nanosleep(78);
         #pragma unroll
         for(int a=0;a<B;a++)if(pending&(1u<<a))val[a]=sweep22::load((U*)h->output+kk[a]);
         #pragma unroll
         for(int a=0;a<B;a++)if(ticket22::fresh(val[a],id))pending&=~(1u<<a);
      }
      #pragma unroll
      for(int a=0;a<B;a++){
         int k=kk[a];
         if(k>=0)out[pos(k,m)]=ticket22::decoded(val[a],(U*)h[1].output+k,step,fault);
      }
  }
}


__global__ void demand147(WarmList table){
    warm16(table,7,blockIdx.x,gridDim.x,true);
}
__global__ void forward143(const U*__restrict__ local,U*__restrict__ dst,U*seq,int m,int bands,WarmList table,const int*active){
   int i=blockIdx.x,t=threadIdx.x;
   if(i>=bands){if(active&&(*active&2))warm16(table,7,i-bands,gridDim.x-bands,(*active&4)!=0);return;}
   U next=seq[i]+1;
   for(int k=256*i+t;k<m*1280;k+=256*bands)dst[k]=local[k];
   if(!t)seq[i]=next;
}

__global__ void finish(const U*__restrict__ local,U*__restrict__ out,Region*h,U*seq,int rank,int m,int bands,int ratio,int gap,
                       WarmList table,int active){
 int i=blockIdx.x,t=threadIdx.x,T=blockDim.x;
 if(i>=bands){if(active)warm16(table,7,i-bands,gridDim.x-bands,true);return;}
 U step=seq[i]+1;unsigned id=(step-1)%127+1;U tag=ticket22::stamp(id);
 int base=((m*80)*i/bands)*16,end=((m*80)*(i+1)/bands)*16;
 int units=(end-base)/16,den=leg(8,ratio,8);
 int lo=base+16*(units*leg(rank,ratio,8)/den);
 int hi=base+16*(units*leg(rank+1,ratio,8)/den);
 auto*fault=h->fault+rank;
 __syncthreads();
 if(!t){seq[i]=step;sweep22::delay(gap*i);}
 __syncthreads();
 for(int k=lo+t;k<hi;k+=T){
    U v[8];unsigned retry=0;
    #pragma unroll
    for(int d=0;d<8;d++){
       if(d==rank){v[d]=local[pos(k,m)];continue;}
       v[d]=sweep22::load((U*)h->inputs[d]+k);
       retry|=unsigned(!ticket22::fresh(v[d],id))<<d;
    }
    U start=clock64();
    while(retry){
       if(clock64()-start>1500000000ULL){announce(fault,step);break;}
       __nanosleep(66);
       #pragma unroll
       for(int d=0;d<8;d++)if(retry&(1u<<d)){
          v[d]=sweep22::load((U*)h->inputs[d]+k);
          if(ticket22::fresh(v[d],id))retry&=~(1u<<d);
       }
    }
    #pragma unroll
    for(int d=0;d<8;d++)if(d!=rank)v[d]=ticket22::decoded(v[d],(U*)h[1].inputs[d]+k,step,fault);
    U a=ticket22::fsum<8>(v);out[pos(k,m)]=a;
    ticket22::write((U*)h->output+k,(U*)h[1].output+k,a,tag,step);
 }
 __syncthreads();if(!t)sweep22::delay(630);__syncthreads();
 for(int j=base+t;j<end-hi+lo;j+=T){
    int k=j<lo?j:j+hi-lo;
    U got=ticket22::poll((U*)h->output+k,id,fault);
    out[pos(k,m)]=ticket22::decoded(got,(U*)h[1].output+k,step,fault);
 }
}

template<int B>__device__ __forceinline__ void gather54(int order,int begin,int end,int lo,int hi,
    int t,unsigned id,U step,U*in54,U*splout,U*out,Word*error,int m){

    // Issue all loads in a block before polling the stale subset.
    // Full-epoch spill validation remains in decoded().
    const int length=end-hi+lo-begin;
    const int n=(length+255)>>8;
    #pragma unroll 1
    for(int j=0;j<n;j+=B){
        int kk[B];U words[B];unsigned pending=0u;
        #pragma unroll
        for(int a=0;a<B;a++){
            int piece=j+a;
            int bucket=order==1?n-1-piece:order==2?(piece+1==n?0:piece+1):piece;
            int loc=t+bucket*256;
            int off=begin+loc;
            kk[a]=(piece>=n||loc<0||loc>=length)?-1:(off<lo?off:off+hi-lo);
            words[a]=kk[a]<0?0:sweep22::load(in54+kk[a]);
        }
        #pragma unroll
        for(int a=0;a<B;a++)
            if(kk[a]>=0&&!ticket22::fresh(words[a],id))pending|=1u<<a;
        const U stamp=clock64();
        while(pending){
            if(clock64()-stamp>1500000000ULL){announce(error,step);break;}
            __nanosleep(78);
            #pragma unroll
            for(int a=0;a<B;a++)
                if(pending&(1u<<a))words[a]=sweep22::load(in54+kk[a]);
            #pragma unroll
            for(int a=0;a<B;a++)
                if(ticket22::fresh(words[a],id))pending&=~(1u<<a);
        }
        #pragma unroll
        for(int a=0;a<B;a++){
            int k=kk[a];if(k>=0)out[pos(k,m)]=ticket22::decoded(words[a],splout+k,step,error);
        }
    }
}
__global__ void issued54(const U*__restrict__ local,U*__restrict__ out,Region*h,U*seq,int rank,int m,int bands,int ratio,int gap,
                       WarmList table,int active,int order,int batch,int after){
 int i=blockIdx.x,t=threadIdx.x,T=blockDim.x;
 if(i>=bands){if(active)warm16(table,7,i-bands,gridDim.x-bands,true);return;}
 U step=seq[i]+1;unsigned id=(step-1)%127+1;U tag=ticket22::stamp(id);
 int base=((m*80)*i/bands)*16,end=((m*80)*(i+1)/bands)*16;
 int units=(end-base)/16,den=leg(8,ratio,8);
 int lo=base+16*(units*leg(rank,ratio,8)/den);
 int hi=base+16*(units*leg(rank+1,ratio,8)/den);
 auto*fault=h->fault+rank;
 __syncthreads();
 if(!t){seq[i]=step;sweep22::delay(gap*i);}
 __syncthreads();
 for(int k=lo+t;k<hi;k+=T){
    U v[8];unsigned retry=0;
    #pragma unroll
    for(int d=0;d<8;d++){
       if(d==rank){v[d]=local[pos(k,m)];continue;}
       v[d]=sweep22::load((U*)h->inputs[d]+k);
       retry|=unsigned(!ticket22::fresh(v[d],id))<<d;
    }
    U start=clock64();
    while(retry){
       if(clock64()-start>1500000000ULL){announce(fault,step);break;}
       __nanosleep(66);
       #pragma unroll
       for(int d=0;d<8;d++)if(retry&(1u<<d)){
          v[d]=sweep22::load((U*)h->inputs[d]+k);
          if(ticket22::fresh(v[d],id))retry&=~(1u<<d);
       }
    }
    #pragma unroll
    for(int d=0;d<8;d++)if(d!=rank)v[d]=ticket22::decoded(v[d],(U*)h[1].inputs[d]+k,step,fault);
    U a=ticket22::fsum<8>(v);out[pos(k,m)]=a;
    ticket22::write((U*)h->output+k,(U*)h[1].output+k,a,tag,step);
 }

 __syncthreads();if(!t)sweep22::delay(after);__syncthreads();
 #define OUT54(B) gather54<B>(order,base,end,lo,hi,t,id,step,(U*)h->output,(U*)h[1].output,out,fault,m)
 if(batch==2){OUT54(2);}else if(batch==3){OUT54(3);}else{OUT54(5);}
 #undef OUT54
}

__global__ void packsc54(const unsigned char*src,unsigned char*dst,int size){
 for(int k=threadIdx.x+blockIdx.x*blockDim.x;k<size/2;k+=gridDim.x*blockDim.x){
    int i=8*(k/4)+(k%4);
    int a=int(src[i])-112,b=int(src[i+4])-112;
    dst[k]=unsigned(a|(b<<4));
 }
}
using exact54=int(*)(const U*,U*,Region*,U*,int,int,const WarmList*,const int*,int,int,cudaStream_t);
struct Card{
  cudaStream_t s;
  cudaGraph_t graph;cudaGraphExec_t launch;
  H *x,*shared,*base,*raw,*local,*output,*expected;
  int *ids,*locks,*flag;
  unsigned char *w,*sc,*bank,*sc54;float*temp;
  unsigned *bad,*events,*seq;
  U *generation,*epoch,*clk;
  Region*mapped;
};
struct Api{
 using Push=int(*)(const void*,const void*,const void*,void*,const int*,const int*,const int*,
            int,int,int,int,int,int,int,cudaStream_t,const end22::Params*,Region*,const WarmList*,const int*);
 Push push;
 using Combined193=int(*)(const void*,const void*,const void*,void*,const int*,const int*,const int*,
            int,int,int,int,int,int,int,cudaStream_t,const end22::Params*,Region*,const WarmList*,const int*,U*,int);
 Combined193 direct,wide,tail;
 exact54 take;
 exact54 before,reverse;
 using down132=int(*)(const void*,const void*,const void*,void*,const int*,const int*,const int*,int,int,int,int,int,cudaStream_t,const end22::Params*);
 down132 registered;
 using original=int(*)(const void*,const void*,const void*,void*,void*,int*,const int*,const int*,const int*,const float*,int,int,int,int,int,cudaStream_t);
 using notify=int(*)(const void*,const void*,const void*,void*,void*,int*,const int*,const int*,const int*,const float*,int,int,int,int,int,cudaStream_t,const end22::Params*);
 using oldreduce=int(*)(const Vec*,const Vec*,Vec*,Region*,unsigned*,int,int,cudaStream_t,Plan,int,const WarmList*,int,int,const int*);
 original orig,group;notify emit;oldreduce legacy;
 static void*symbol(const char*file,const char*name){
     void*h=dlopen(file,RTLD_NOW|RTLD_LOCAL);if(!h){fprintf(stderr,"load %s %s\n",file,dlerror());std::exit(5);}
     void* op=dlsym(h,name);if(!op)std::exit(9);return op;
 }
 Api(){
    direct=(Combined193)symbol("./libdirect193.so","send193");
    wide=(Combined193)symbol("./libdirect201.so","send201");
    tail=(Combined193)symbol("./libdirect209.so","send209");
    assert(((int(*)())symbol("./libdirect209.so","size209"))()==sizeof(Region));
    push=(Push)symbol("./libbeam148.so","push148");
    take=(exact54)symbol("./libbeam148.so","take148");
    auto size=(int(*)())symbol("./libbeam148.so","size148");
    assert(size()==sizeof(Region));
    registered=(down132)symbol("../route80/libdown115.so","down115");
    reverse=(exact54)symbol("./librelay57.so","column57");
    before=(exact54)symbol("./libendbus22.so","endbus22");
    orig=(original)symbol("../../../vr18vk4/vllm/model_executor/layers/fused_moe/experts/libshort.so","gemm");
    group=(original)symbol("../experts22/libdown22.so","down22");
    emit=(notify)symbol("../experts22/libscaleend24.so","enddown22");
    legacy=(oldreduce)symbol("../../../vr18vk4/vllm_sm80/distributed/libselect.so","anticipate16b");
 }
};
Plan plan(int m){
 if(m==4)return {8,0,3,4700,256,44,1};
 if(m==5)return {8,0,4,4700,256,44,2};
 if(m==6)return {8,0,6,3200,256,44,2};
 if(m==8)return {8,0,8,3900,256,44,2};
 return {8,0,8,3200,256,44,2};
}
WarmList warm(Card&c,int m,bool full){
    WarmList z{};int len=0;
    auto add=[&](int n){if(!full)n=256;z.span[z.count++]={c.bank+len,n,0};len+=n;};
    add(5120*1792);add(1280*4096);
    if(m<=5){add(5120*1792/32);add(1280*4096/32);}
    if(m==5){add(1024*4096);z.unused=1;}
    assert(admissible(z)&&len<=SPACE);
    return z;
}
struct Option{int slot,mode,bands,ratio,gap,n,order,after,width,unroll,special,grouping,variant;};
std::vector<Option> options(int phase,int m){
    std::vector<Option> v;
    assert((m==4||m==5||m==6||m==8)&&phase>0);
    int bands=m==6?6:8;
    int jobs=m<=5?192:128,lag=m<=5?650:0,early=m==4?2:3,group=m==4?1:2,owner=m==8?4:5;
    v.push_back({0,4,bands,early,lag,jobs,449,0,2,2,1,group,owner});
    v.push_back({1,4,bands,early,lag,jobs,449,0,2,2,1,group,owner});
    v.push_back({2,4,bands,early,lag,jobs,451,0,2,2,1,group,owner});
    v.push_back({3,4,bands,early,lag,jobs,5,0,2,2,1,group,owner});
    v.push_back({4,4,bands,early,lag,jobs,517,0,2,2,1,group,owner});
    v.push_back({5,4,bands,early,lag,jobs,1541,0,2,2,1,group,owner});
    v.push_back({6,4,bands,early,lag,jobs,7,0,2,2,1,group,owner});
    v.push_back({7,4,bands,early,lag,jobs,519,0,2,2,1,group,owner});
    v.push_back({8,4,bands,early,lag,jobs,1543,0,2,2,1,group,owner});
    v.push_back({9,4,bands,early,lag,jobs,9,0,2,2,1,group,owner});
    v.push_back({10,4,bands,early,lag,jobs,521,0,2,2,1,group,owner});
    v.push_back({11,4,bands,early,lag,jobs,1545,0,2,2,1,group,owner});
    v.push_back({12,4,bands,early,lag,jobs,11,0,2,2,1,group,owner});
    v.push_back({13,4,bands,early,lag,jobs,523,0,2,2,1,group,owner});
    v.push_back({14,4,bands,early,lag,jobs,1547,0,2,2,1,group,owner});
    v.push_back({15,4,bands,early,lag,jobs,13,0,2,2,1,group,owner});
    v.push_back({16,4,bands,early,lag,jobs,525,0,2,2,1,group,owner});
    v.push_back({17,4,bands,early,lag,jobs,1549,0,2,2,1,group,owner});
    v.push_back({18,4,bands,early,lag,jobs,15,0,2,2,1,group,owner});
    v.push_back({19,4,bands,early,lag,jobs,527,0,2,2,1,group,owner});
    v.push_back({20,4,bands,early,lag,jobs,1551,0,2,2,1,group,owner});
    v.push_back({21,4,bands,early,lag,jobs,17,0,2,2,1,group,owner});
    v.push_back({22,4,bands,early,lag,jobs,529,0,2,2,1,group,owner});
    v.push_back({23,4,bands,early,lag,jobs,1553,0,2,2,1,group,owner});
    v.push_back({24,4,bands,early,lag,jobs,19,0,2,2,1,group,owner});
    v.push_back({25,4,bands,early,lag,jobs,531,0,2,2,1,group,owner});
    v.push_back({26,4,bands,early,lag,jobs,1555,0,2,2,1,group,owner});
    v.push_back({27,4,bands,early,lag,jobs,25,0,2,2,1,group,owner});
    v.push_back({28,4,bands,early,lag,jobs,537,0,2,2,1,group,owner});
    v.push_back({29,4,bands,early,lag,jobs,1561,0,2,2,1,group,owner});
    v.push_back({30,4,bands,early,lag,jobs,27,0,2,2,1,group,owner});
    v.push_back({31,4,bands,early,lag,jobs,539,0,2,2,1,group,owner});
    v.push_back({32,4,bands,early,lag,jobs,1563,0,2,2,1,group,owner});
    v.push_back({33,4,bands,early,lag,jobs,33,0,2,2,1,group,owner});
    v.push_back({34,4,bands,early,lag,jobs,545,0,2,2,1,group,owner});
    v.push_back({35,4,bands,early,lag,jobs,1569,0,2,2,1,group,owner});
    v.push_back({36,4,bands,early,lag,jobs,35,0,2,2,1,group,owner});
    v.push_back({37,4,bands,early,lag,jobs,547,0,2,2,1,group,owner});
    v.push_back({38,4,bands,early,lag,jobs,1571,0,2,2,1,group,owner});
    v.push_back({39,4,bands,early,lag,jobs,69,0,2,2,1,group,owner});
    v.push_back({40,4,bands,early,lag,jobs,581,0,2,2,1,group,owner});
    v.push_back({41,4,bands,early,lag,jobs,133,0,2,2,1,group,owner});
    v.push_back({42,4,bands,early,lag,jobs,645,0,2,2,1,group,owner});
    v.push_back({43,4,bands,early,lag,jobs,197,0,2,2,1,group,owner});
    v.push_back({44,4,bands,early,lag,jobs,709,0,2,2,1,group,owner});
    v.push_back({45,4,bands,early,lag,jobs,261,0,2,2,1,group,owner});
    v.push_back({46,4,bands,early,lag,jobs,773,0,2,2,1,group,owner});
    v.push_back({47,4,bands,early,lag,jobs,325,0,2,2,1,group,owner});
    v.push_back({48,4,bands,early,lag,jobs,837,0,2,2,1,group,owner});
    v.push_back({49,4,bands,early,lag,jobs,389,0,2,2,1,group,owner});
    v.push_back({50,4,bands,early,lag,jobs,901,0,2,2,1,group,owner});
    v.push_back({51,4,bands,early,lag,jobs,73,0,2,2,1,group,owner});
    v.push_back({52,4,bands,early,lag,jobs,585,0,2,2,1,group,owner});
    v.push_back({53,4,bands,early,lag,jobs,137,0,2,2,1,group,owner});
    v.push_back({54,4,bands,early,lag,jobs,649,0,2,2,1,group,owner});
    v.push_back({55,4,bands,early,lag,jobs,201,0,2,2,1,group,owner});
    v.push_back({56,4,bands,early,lag,jobs,713,0,2,2,1,group,owner});
    v.push_back({57,4,bands,early,lag,jobs,265,0,2,2,1,group,owner});
    v.push_back({58,4,bands,early,lag,jobs,777,0,2,2,1,group,owner});
    v.push_back({59,4,bands,early,lag,jobs,329,0,2,2,1,group,owner});
    v.push_back({60,4,bands,early,lag,jobs,841,0,2,2,1,group,owner});
    v.push_back({61,4,bands,early,lag,jobs,393,0,2,2,1,group,owner});
    v.push_back({62,4,bands,early,lag,jobs,905,0,2,2,1,group,owner});
    v.push_back({63,4,bands,early,lag,jobs,81,0,2,2,1,group,owner});
    v.push_back({64,4,bands,early,lag,jobs,593,0,2,2,1,group,owner});
    v.push_back({65,4,bands,early,lag,jobs,145,0,2,2,1,group,owner});
    v.push_back({66,4,bands,early,lag,jobs,657,0,2,2,1,group,owner});
    v.push_back({67,4,bands,early,lag,jobs,209,0,2,2,1,group,owner});
    v.push_back({68,4,bands,early,lag,jobs,721,0,2,2,1,group,owner});
    v.push_back({69,4,bands,early,lag,jobs,273,0,2,2,1,group,owner});
    v.push_back({70,4,bands,early,lag,jobs,785,0,2,2,1,group,owner});
    v.push_back({71,4,bands,early,lag,jobs,337,0,2,2,1,group,owner});
    v.push_back({72,4,bands,early,lag,jobs,849,0,2,2,1,group,owner});
    v.push_back({73,4,bands,early,lag,jobs,401,0,2,2,1,group,owner});
    v.push_back({74,4,bands,early,lag,jobs,913,0,2,2,1,group,owner});
    v.push_back({75,4,bands,early,0,jobs,5,0,2,2,1,group,owner});
    v.push_back({76,4,bands,early,0,jobs,7,0,2,2,1,group,owner});
    v.push_back({77,4,bands,early,1450,jobs,5,0,2,2,1,group,owner});
    v.push_back({78,4,bands,early,1450,jobs,7,0,2,2,1,group,owner});
    v.push_back({79,4,bands,early,0,jobs,9,0,2,2,1,group,owner});
    v.push_back({80,4,bands,early,0,jobs,11,0,2,2,1,group,owner});
    v.push_back({81,4,bands,early,1450,jobs,9,0,2,2,1,group,owner});
    v.push_back({82,4,bands,early,1450,jobs,11,0,2,2,1,group,owner});
    v.push_back({83,4,bands,early,0,jobs,17,0,2,2,1,group,owner});
    v.push_back({84,4,bands,early,0,jobs,19,0,2,2,1,group,owner});
    v.push_back({85,4,bands,early,1450,jobs,17,0,2,2,1,group,owner});
    v.push_back({86,4,bands,early,1450,jobs,19,0,2,2,1,group,owner});
    return v;
}
void schedule(int*m,int k,int span,int seed){
    std::mt19937 gen(seed);
    for(int b=0;b<ST;b++){
       int* z=m+b*ROUTE;
       int n=std::min(span,k*6);int target=std::min(n,3*k+2+(b*3)%5);
       if(b==1)target=6;
       if(b==2)target=n;
       std::fill(z,z+384,k*6);std::fill(z+384,z+ROUTE,0);
       std::vector<int> keys(span);std::iota(keys.begin(),keys.end(),0);
       std::shuffle(keys.begin(),keys.end(),gen);keys.resize(target);std::sort(keys.begin(),keys.end());
       std::vector<int> index(target),slots(target);std::iota(index.begin(),index.end(),0);
       std::shuffle(index.begin(),index.end(),gen);
       for(int j=0;j<6*k;j++){
          int col=index[j%target];assert(slots[col]<8);z[col*8+slots[col]++]=j;
       }
       for(int j=0;j<target;j++)z[384+j]=keys[j];
       z[432]=target*8;
    }
}
void down(Api&api,Card&c,H*dst,int b,int m,int r,int arm,const Option*opt=nullptr,WarmList table={},int blocks=0){
    auto*ids=c.ids+b*ROUTE;
    auto*x=c.x+K*b*6*m;
    auto*s=c.shared+D*b*m;
    #define CALL22 x,c.w,c.sc,dst,c.temp,c.locks,ids,ids+384,ids+432,nullptr,m*6,D,K,1,1,c.s
    if(arm<2)C22(api.orig(CALL22));
    else if(arm<4)C22(api.group(CALL22));
    else{
       end22::Params p{(U*)s,(U*)c.local,c.events,c.generation,(U*)c.mapped[1].inputs[r],(U*)c.mapped[2].inputs[r],c.bad,2,0};
       if(!opt)std::exit(21);
       p.local=(U*)(c.output+b*m*D);
       auto fn=opt->slot?api.tail:(m==8?api.wide:api.direct);
       C22(fn(x,c.w,c.sc54,dst,ids,ids+384,ids+432,m,opt->grouping,opt->variant,opt->gap,opt->ratio,opt->n,r,c.s,
              &p,c.mapped+1,&table,c.flag+1,c.epoch,opt->slot?opt->order:1));
    }
    #undef CALL22
}
#include "inner209.cuh"
}
int main(int argc,char**argv){
 if(argc!=6||!std::getenv("AUTHORIZED_IDLE_BENCHMARK")||atoi(argv[1])!=8)return 1;
 int phase=atoi(argv[2]),reps=atoi(argv[3]),seed=atoi(argv[4]);
 if(phase<1||phase>2||reps<1||reps>24||seed<=0)return 2;
 ffn22::run(phase,reps,seed);return 0;
}

