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
__device__ __forceinline__ void finalize(Params p,const U*raw,int m,int experts,int col,Region*h,int rank,int ownership,int pace,int lag,U*seq_out,int policy){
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
           if(col<(m==6?6:8)){
              if(seq_out[col]+1u!=gen)atomicExch(p.error,4);
              seq_out[col]=gen;
           }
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
       const bool self=(policy&1)&&owner142(col*m+row,ownership)==rank;
       if(p.mode==2){
           // Single writer for every stripe, fixed source, consecutive full
           // epochs. Never leave a tag stale through the 127-round wrap.
           if(!self||((seq-1)&31u)==0u)packed(p.data+k,p.spill+k,a,seq);
       }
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

   if(!(policy&2))__syncthreads();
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
template<int B>__device__ __forceinline__ U rot(U v){
    return __funnelshift_l(v,v,B);
}
template<int M>__device__ __forceinline__ uint4 expand254(U w,U a,U b){
    constexpr U bits=0x81c081c0u;
    if constexpr((M&3)==0){
        auto one=[](U v){return ((v&0x70007000u)>>6)|(v&0x80008000u);};
        return make_uint4(mul(one(w<<12),a),mul(one(w<<4),b),
                          mul(one(w<<8),a),mul(one(w),b));
    }else if constexpr((M&3)==1){
        U next=rot<26>(w);
        U bot=(next&0xdc01dc01u)|(w&0x00880088u);
        U top=(next&0x01dc01dcu)|(w&0x88008800u);
        return make_uint4(mul(rot<12>(bot)&bits,a),mul((top<<4)&bits,b),
                          mul(rot<8>(bot)&bits,a),mul(top&bits,b));
    }else if constexpr((M&3)==2){
        // Unpack two nibbles into two adjacent exponent-byte groups.
        U lo=((w<<6)&0x1dc01dc0u)|(rot<12>(w)&0x80088008u);
        U hi=((w>>2)&0x1dc01dc0u)|(rot<4>(w)&0x80088008u);
        return make_uint4(mul(lo&bits,a),mul(hi&bits,b),
                          mul(rot<28>(lo)&bits,a),mul(rot<28>(hi)&bits,b));
    }else{
        U s=0x80008000u,v=0x01c001c0u;
        return make_uint4(mul(((w<<12)&s)|((w<<6)&v),a),mul(((w<<4)&s)|((w>>2)&v),b),
                          mul(((w<<8)&s)|((w<<2)&v),a),mul((w&s)|((w>>6)&v),b));
    }
}

template<int Variant>
__device__ __forceinline__ uint2 scales532(U bits,int shift){
    // Code c in 1..15. In each BF16 half the two powers of two collapse
    // to exponent 238+c. The scale planes retain their original bits.
    if constexpr(Variant==0){
        U v=(bits>>shift)&0x000f000fu;
        U pair=0x77007700u+(v<<7);
        return make_uint2(__byte_perm(pair,0,0x1010),__byte_perm(pair,0,0x3232));
    }else if constexpr(Variant==1){
        U bot=(bits>>shift)&15u,top=(bits>>(shift+16))&15u;
        return make_uint2((238u+bot)*0x00800080u,(238u+top)*0x00800080u);
    }else{
        U bot=(bits>>shift)&15u,top=(bits>>(shift+16))&15u;
        return make_uint2(0x77007700u+bot*0x00800080u,0x77007700u+top*0x00800080u);
    }
}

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
        uint2 word=scales532<Typ/4>(e,shift);
        U lo=word.x,hi=word.y;
        acc[j]=mma(expand254<Typ>(reinterpret_cast<U*>(&d0)[j],lo,hi),a,acc[j]);
        acc[j]=mma(expand254<Typ>(reinterpret_cast<U*>(&d1)[j],lo,hi),b,acc[j]);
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
       end22::Params packet,int grouping,Region*h,int rank,int ownership,int pace,int lag,WarmList list143,int prewarm,const int*enabled,int early,unsigned long long*seq_out,int policy){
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
    if(packet.mode)end143::finalize(packet,reinterpret_cast<const end22::U*>(out),m,n,col,h,rank,ownership,pace,lag,seq_out,policy);
}
}

namespace ffn148 {
__global__ void forward143(const U*__restrict__ local,U*__restrict__ dst,U*seq,int m,int bands,WarmList table,const int*active){
   int i=blockIdx.x,t=threadIdx.x;
   if(i>=bands){if(active&&(*active&2))warm16(table,7,i-bands,gridDim.x-bands,(*active&4)!=0);return;}
   U next=seq[i]+1;
   for(int k=256*i+t;k<m*1280;k+=256*bands)dst[k]=local[k];
   if(!t)seq[i]=next;
}


}
static bool params148(int m,int grouping,int owner,int lag,int early,int jobs){
    return (m==4||m==5||m==6||m==8)&&(grouping==1||grouping==2||grouping==4||grouping==8)&&
        1<=owner&&owner<=5&&(lag==0||lag==650||lag==1450||lag==1600||lag==2600||lag==3200)&&
        early>=0&&early<=3&&(jobs==128||jobs==192||jobs==256||jobs==384);
}
extern "C" __attribute__((visibility("default")))
int send536(const unsigned*x,const uint4*w,const unsigned*s,__nv_bfloat16*y,
 const int*order,const int*expert,const int*length,int m,int grouping,int owner,int lag,int early,int jobs,int rank,
 cudaStream_t st,const end22::Params*msg,Region*host,const WarmList*table,const int*enabled,U*seq_out,int policy){
 if(!seq_out||uintptr_t(seq_out)%8||policy<0||policy>3)return -9;
 if(!x||!w||!s||!y||!order||!expert||!length||uintptr_t(x)%4||uintptr_t(w)%16||uintptr_t(s)%4||uintptr_t(y)%8)return -1;
 if(!params148(m,grouping,owner,lag,early,jobs)||rank<0||rank>=8)return -2;
 if(!host||!table||!enabled||!msg||!admissible(*table))return -3;
 end22::Params packet=*msg;
 if(packet.mode!=2||!packet.error||!packet.side||!packet.local||!packet.arrivals||!packet.epochs)return -4;
 if(packet.data!=(U*)host->inputs[rank]||packet.spill!=(U*)host[1].inputs[rank]||uintptr_t(packet.local)%8||uintptr_t(packet.side)%8)return -5;
 column143::project<2,2,11,1><<<240*m+jobs,128,0,st>>>(x,w,s,y,order,expert,length,m,packet,grouping,
         host,rank,owner,0,lag,*table,jobs,enabled,early,seq_out,policy);
 return int(cudaPeekAtLastError());
}
extern "C" __attribute__((visibility("default"))) int size536(){return sizeof(Region);}

extern "C" __attribute__((visibility("default"))) int occupancy536(){
    int count=0,active=0;
    if(cudaGetDevice(&active)!=cudaSuccess)return -1;
    cudaDeviceProp device{};
    if(cudaGetDeviceProperties(&device,active)!=cudaSuccess||device.major!=8||device.minor!=9)return -2;
    if(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&count,column143::project<2,2,11,1>,128,0)!=cudaSuccess)return -3;
    return count*device.multiProcessorCount;
}
