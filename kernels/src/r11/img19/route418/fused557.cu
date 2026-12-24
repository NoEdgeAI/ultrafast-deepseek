// Calls only for smooth TP8 captures using an unmodified ordered MXFP8
// output projection, with a private host region per verification width.
#include "combined.cuh"
namespace headed151 {
using namespace ticket22;
using sweep22::load;using sweep22::delay;
__device__ __forceinline__ U seven71(
    U local,const U*base,const U*spill,int rank,int k,unsigned id,U step,Word*error){
    
    constexpr int S=WIDTH/8;
    U words[7];int slot[7];unsigned stale=0;
    #pragma unroll
    for(int i=0;i<7;i++)slot[i]=k+(i+(i>=rank))*S;
        asm volatile(
         "ld.relaxed.sys.global.u64 %0,[%7];\n"
         "ld.relaxed.sys.global.u64 %1,[%8];\n"
         "ld.relaxed.sys.global.u64 %2,[%9];\n"
         "ld.relaxed.sys.global.u64 %3,[%10];\n"
         "ld.relaxed.sys.global.u64 %4,[%11];\n"
         "ld.relaxed.sys.global.u64 %5,[%12];\n"
         "ld.relaxed.sys.global.u64 %6,[%13];\n"
        :"=l"(words[0]),"=l"(words[1]),"=l"(words[2]),"=l"(words[3]),"=l"(words[4]),"=l"(words[5]),"=l"(words[6])
        :"l"(base+slot[0]),"l"(base+slot[1]),"l"(base+slot[2]),"l"(base+slot[3]),"l"(base+slot[4]),"l"(base+slot[5]),"l"(base+slot[6]):"memory");
    #pragma unroll
    for(int i=0;i<7;i++)stale|=(!fresh(words[i],id))<<i;
    U start=clock64();
    while(stale){
        if(clock64()-start>1500000000ULL){announce(error,id);return 0;}
        __nanosleep(75);
        #pragma unroll
        for(int i=0;i<7;i++)if(stale&(1u<<i))words[i]=load(base+slot[i]);
        #pragma unroll
        for(int i=0;i<7;i++)if(fresh(words[i],id))stale&=~(1u<<i);
    }
    U a[8];
    #pragma unroll
    for(int i=0;i<7;i++)words[i]=decoded(words[i],spill+slot[i],step,error);
    #pragma unroll
    for(int i=0;i<8;i++){
        if(i==0)a[i]=rank==0?local:words[0];
        else if(i==7)a[i]=rank==7?local:words[6];
        else a[i]=rank==i?local:(rank<i?words[i-1]:words[i]);
    }
    return fsum<8>(a);
}
template<int B>__device__ __forceinline__ void read151(int order,int begin,int end,int lo,int hi,
    int t,unsigned id,U step,U*out,U*splout,U*y,Word*error){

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
            words[a]=kk[a]<0?0:load(out+kk[a]);
        }
        #pragma unroll
        for(int a=0;a<B;a++)
            if(kk[a]>=0&&!fresh(words[a],id))pending|=1u<<a;
        const U stamp=clock64();
        while(pending){
            if(clock64()-stamp>1500000000ULL){announce(error,id);break;}
            __nanosleep(78);
            #pragma unroll
            for(int a=0;a<B;a++)
                if(pending&(1u<<a))words[a]=load(out+kk[a]);
            #pragma unroll
            for(int a=0;a<B;a++)
                if(fresh(words[a],id))pending&=~(1u<<a);
        }
        #pragma unroll
        for(int a=0;a<B;a++){
            int k=kk[a];if(k>=0)y[k]=decoded(words[a],splout+k,step,error);
        }
    }
}
template<int N,int Policy,int K>
__device__ __forceinline__ void pass(int i,const U* __restrict__ x,U* __restrict__ y,Region*h,unsigned*q,int rank,
                       int n,int skew,int warm,int late,int weight,int g,const U*shared,int batch51,int order51,int prefix){
    const int t=threadIdx.x,T=blockDim.x;
    U*sequence=reinterpret_cast<U*>(q);
    U step=sequence[i]+1;
    if(step>=(1ULL<<56)){if(!t)announce(h->fault+rank,step);return;}
    const unsigned id=unsigned((step-1)%127)+1;
    const U tag=stamp(id);
    const int packets=n/16;
    int begin=(packets*i/g)*16,end=(packets*(i+1)/g)*16;
    const int span=(end-begin)/16,den=leg(N,weight,N);
    int lo=begin+16*(span*leg(rank,weight,N)/den);
    int hi=begin+16*(span*leg(rank+1,weight,N)/den);
    Word*error=h->fault+rank;
    U*in=(U*)h->inputs[0],*spill=(U*)h[1].inputs[0];
    U*out=(U*)h->output,*splout=(U*)h[1].output;
    __syncthreads();
    if(!t){sequence[i]=step;delay(i*skew);}
    __syncthreads();
    for(int j=begin+t;j<end-hi+lo;j+=T){
       int k=(j<lo)?j:j+hi-lo, idx=k+rank*(WIDTH/8);
       if(k-begin>=prefix*8)write(in+idx,spill+idx,joint::part4<K>(x,shared,k),tag,step);
    }
    __syncthreads();
    if(!t)delay(warm);
    if constexpr(Policy&1)if(t<N&&t!=rank)poll(in+t*(WIDTH/8)+hi-1,id,error);
    __syncthreads();
    for(int k=lo+t;k<hi;k+=T){
        static_assert(N==8);
        U c=seven71(joint::part4<K>(x,shared,k),in,spill,rank,k,id,step,error);
        y[k]=c;write(out+k,splout+k,c,tag,step);
    }
    __syncthreads();
    if(!t)delay(late);
    if constexpr(Policy&2)if(t<N&&t!=rank){
        int until=begin+16*(span*leg(t+1,weight,N)/den);
        poll(out+until-1,id,error);
    }
    __syncthreads();

    #define FETCH51(B) read151<B>(order51,begin,end,lo,hi,t,id,step,out,splout,y,error)
    if(batch51==2){FETCH51(2);}
    else if(batch51==3){FETCH51(3);}
    else if(batch51==4){FETCH51(4);}
    else if(batch51==5){FETCH51(5);}
    else{
        for(int j=begin+t;j<end-hi+lo;j+=T){
            int k=j<lo?j:j+hi-lo;
            U v=poll(out+k,id,error);
            y[k]=decoded(v,splout+k,step,error);
        }
    }
    #undef FETCH51
}

}

#include <cuda/atomic>
#include <cuda_fp8.h>
namespace at151 {
using bf=__nv_bfloat16;
using bf2=__nv_bfloat162;
using u=uint32_t;using b=uint8_t;
struct State{
   U* epochs;
   unsigned* arrive;
   U* dst;
   Region* host;
   int rank,group,owner,pace,late,warm,prefix,span;
};
__device__ __forceinline__ int who(int k,int ownership){
   if(ownership==0)return (k/32)&7;
   if(ownership==1)return (k/16)&7;
   int lane=(ownership==2?k/32:k/16)%10;
   return lane==8?0:lane==9?6:lane;
}
__device__ __forceinline__ int index(int k,int m){
    int tile=k/(8*m);
    return (k/8-tile*m)*1280+tile*8+(k&7);
}
__device__ __forceinline__ float4 outer(uint4 a,u x,u y){
    float4 f;
    asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
     : "=f"(f.x),"=f"(f.y),"=f"(f.z),"=f"(f.w)
     : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(x),"r"(y),"f"(0.f));
    return f;
}
__device__ __forceinline__ u exponent(uint2 a,uint2 b){
    const u k=0x7fff7fffu;
    u p=__vmaxu2(a.x&k,a.y&k);
    u q=__vmaxu2(b.x&k,b.y&k);
    u both=__vmaxu2(p,q);
    u z=max(both&65535u,both>>16);
    z=max(z,__shfl_xor_sync(0xffffffffu,z,1));
    z=max(z,__shfl_xor_sync(0xffffffffu,z,2));
    return max(113u,((z+31u)>>7))-8;
}
template<int V>__device__ __forceinline__ u cvt(u x,u exp){
    float2 f;
    if constexpr(V&4){
        bf2 t=*reinterpret_cast<bf2*>(&x);
        u k=((254u-exp)<<7)*65537u;
        bf2 mult=*reinterpret_cast<bf2*>(&k);
        f=__bfloat1622float2(__hmul2(t,mult));
    }else{
        const float inv=__uint_as_float((254u-exp)<<23);
        f.x=__uint_as_float(x<<16)*inv;
        f.y=__uint_as_float(x&0xffff0000u)*inv;
    }
    return (u)__nv_cvt_float2_to_fp8x2(f,__NV_SATFINITE,__NV_E4M3);
}
template<int V>__device__ __forceinline__ u quant(uint2 a,u exp){
    return cvt<V>(a.x,exp)|(cvt<V>(a.y,exp)<<16);
}
template<int V>__device__ __forceinline__ void apply(float4&acc,float4 dot,u w,u e,u f){
    // A valid scale pair yields a normal power of 2 on the whole
    // activation exponent range [105,248]. No special case is omitted.
    float sx,sy;
    if constexpr(V&2){
        sx=__uint_as_float(((w+e)-127u)<<23);
        sy=__uint_as_float(((w+f)-127u)<<23);
    }else{
        sx=exp2f(float(int(w+e)-254));
        sy=exp2f(float(int(w+f)-254));
    }
    acc.x+=dot.x*sx;
    acc.y+=dot.y*sy;
    acc.z+=dot.z*sx;
    acc.w+=dot.w*sy;
}
template<int S,int V>
__device__ __forceinline__ void emit(float4 acc,float*temp,int t,int warp,int lane,int n,int m,int tile,bf*y){
    temp[warp*128+lane]=acc.x;temp[warp*128+lane+32]=acc.y;
    temp[warp*128+lane+64]=acc.z;temp[warp*128+lane+96]=acc.w;
    __syncthreads();
    if(t<128){
        const int r=(V&1)?t/16:2*(lane&3)+((t>>5)&1);
        const int col=(V&1)?(t&15):(lane>>2)+(t>>6)*8;
        const int slot=(V&1)?((t&7)*4+(r>>1)+(r&1)*32+(t&8)*8):t;
        float total=0.f;
        #pragma unroll
        for(int i=0;i<S;i++)total+=temp[128*i+slot];
        if(r<m)y[r*n+tile*16+col]=__float2bfloat16_rn(total);
    }
}
// V controls final store, scale calculation, X multiply and 2-column tile.
// Duplicate FMAs are independent. Each sum follows the original warp order.
template<int S,int K,int V>
__global__ __launch_bounds__(32*S,1)
void layer(const bf*__restrict__ x,const uint4*__restrict__ w,const b*__restrict__ scales,
           bf*__restrict__ y,int m,int n,State ctx,WarmList table,ReadBook18 pre){

    const int block=blockIdx.x;
    const int pivot=ctx.group; // warm insertion before this output tile
    if(block>=pivot&&block<pivot+ctx.warm){
        history_read(table,block-pivot,ctx.warm,pre);
        return;
    }
    const int task=block-(block>=pivot?ctx.warm:0);
    if(task>=160){
       const int i=task-160;
       if(i>=m)return;
       if(!threadIdx.x){
           cuda::atomic_ref<unsigned,cuda::thread_scope_device> gate(ctx.arrive[0]);
           U start=clock64();
           unsigned tag=(unsigned(ctx.epochs[i])+1u)*160u;
           while(gate.load(cuda::memory_order_acquire)!=tag){
              if(clock64()-start>1500000000ULL){announce(ctx.host->fault+ctx.rank,tag);break;}
              __nanosleep(64);
           }
       }
       __syncthreads();
       headed151::pass<8,0,0>(i,reinterpret_cast<const U*>(y),ctx.dst,ctx.host,(unsigned*)ctx.epochs,ctx.rank,m*1280,
              ctx.pace,ctx.owner,ctx.late,2,m,nullptr,m==4?5:3,1,ctx.prefix);
       return;
    }
    constexpr int KB=K/32;
    constexpr bool dual=(V&8)!=0;
    const int t=threadIdx.x,lane=t&31,warp=t>>5,row=lane>>2,col=lane&3;
    const int tile=task*(dual?2:1);
    auto f=make_float4(0,0,0,0),g=make_float4(0,0,0,0);
    #pragma unroll
    for(int j=0;j<(KB+S-1)/S;j++){
        const int p=j*S+warp;
        if(p<KB){
            uint4 a=w[(tile*KB+p)*32+lane],alt{};
            if constexpr(dual)alt=w[((tile+1)*KB+p)*32+lane];
            u scale=(V&16)?scales[(tile*KB+p)*16]:scales[(tile*KB+p)*16+row*2];
            u scale2=0;
            if constexpr(dual){
                if constexpr(V&32)scale2=scale;
                else scale2=scales[((tile+1)*KB+p)*16];
            }
            uint2 u0{},u1{};
            if(row<m){
                auto src=(const uint2*)(x+row*K+p*32)+col;
                u0=src[0];u1=src[4];
            }
            u e=exponent(u0,u1);
            u lo=__shfl_sync(0xffffffffu,e,col*8),hi=__shfl_sync(0xffffffffu,e,col*8+4);
            u a0=quant<V>(u0,e),a1=quant<V>(u1,e);
            apply<V>(f,outer(a,a0,a1),scale,lo,hi);
            if constexpr(dual)apply<V>(g,outer(alt,a0,a1),scale2,lo,hi);
        }
    }
    __shared__ float temp[S*128];
    emit<S,V>(f,temp,t,warp,lane,n,m,tile,y);
    if constexpr(dual){
        __syncthreads();
        emit<S,V>(g,temp,t,warp,lane,n,m,tile+1,y);
    }

    __syncthreads();

    static_assert(dual && S==8 && K==1024);
    const int span=ctx.span;
    const int cluster=task/span;
    const int initial=cluster*span;
    __shared__ int combine557;
    if(!t){
        cuda::atomic_ref<unsigned,cuda::thread_scope_device> ready(ctx.arrive[1+cluster]);
        unsigned prior=ready.fetch_add(1u,cuda::memory_order_acq_rel);
        combine557=(prior+1u==unsigned(span));
        if(combine557)ready.store(0u,cuda::memory_order_release);
    }
    __syncthreads();
    if(!combine557)return;
    if(initial<ctx.prefix){
        int width=span*8;
        int lo=128*leg(ctx.rank,2,8),hi=128*leg(ctx.rank+1,2,8);
        int col=initial*8;
        // Share a common epoch only after the row owners have reached
        // the same complete generation. Read each row's own epoch here.
        for(int at=t;at<m*width;at+=256){
            int r=at/width;
            int column=col+(at-r*width);
            if(column<lo||column>=hi){
                U seq=ctx.epochs[r]+1;
                int k=r*1280+column;
                auto stamp=ticket22::stamp(unsigned((seq-1)%127)+1);
                ticket22::write((U*)ctx.host->inputs[ctx.rank]+k,(U*)ctx.host[1].inputs[ctx.rank]+k,
                    reinterpret_cast<const U*>(y)[k],stamp,seq);
            }
        }
    }
    __syncthreads();
    if(!t){
        cuda::atomic_ref<unsigned,cuda::thread_scope_device> gate(ctx.arrive[0]);
        gate.fetch_add(unsigned(span),cuda::memory_order_acq_rel);
    }
}
}

namespace headed185 {
using namespace ticket22;
using sweep22::load;using sweep22::delay;
__device__ __forceinline__ U seven71(
    U local,const U*base,const U*spill,int rank,int k,unsigned id,U step,Word*error){
    
    constexpr int S=WIDTH/8;
    U words[7];int slot[7];unsigned stale=0;
    #pragma unroll
    for(int i=0;i<7;i++)slot[i]=k+(i+(i>=rank))*S;
        asm volatile(
         "ld.relaxed.sys.global.u64 %0,[%7];\n"
         "ld.relaxed.sys.global.u64 %1,[%8];\n"
         "ld.relaxed.sys.global.u64 %2,[%9];\n"
         "ld.relaxed.sys.global.u64 %3,[%10];\n"
         "ld.relaxed.sys.global.u64 %4,[%11];\n"
         "ld.relaxed.sys.global.u64 %5,[%12];\n"
         "ld.relaxed.sys.global.u64 %6,[%13];\n"
        :"=l"(words[0]),"=l"(words[1]),"=l"(words[2]),"=l"(words[3]),"=l"(words[4]),"=l"(words[5]),"=l"(words[6])
        :"l"(base+slot[0]),"l"(base+slot[1]),"l"(base+slot[2]),"l"(base+slot[3]),"l"(base+slot[4]),"l"(base+slot[5]),"l"(base+slot[6]):"memory");
    #pragma unroll
    for(int i=0;i<7;i++)stale|=(!fresh(words[i],id))<<i;
    U start=clock64();
    while(stale){
        if(clock64()-start>1500000000ULL){announce(error,id);return 0;}
        __nanosleep(75);
        #pragma unroll
        for(int i=0;i<7;i++)if(stale&(1u<<i))words[i]=load(base+slot[i]);
        #pragma unroll
        for(int i=0;i<7;i++)if(fresh(words[i],id))stale&=~(1u<<i);
    }
    U a[8];
    #pragma unroll
    for(int i=0;i<7;i++)words[i]=decoded(words[i],spill+slot[i],step,error);
    #pragma unroll
    for(int i=0;i<8;i++){
        if(i==0)a[i]=rank==0?local:words[0];
        else if(i==7)a[i]=rank==7?local:words[6];
        else a[i]=rank==i?local:(rank<i?words[i-1]:words[i]);
    }
    return fsum<8>(a);
}
template<int B>__device__ __forceinline__ void read151(int order,int begin,int end,int lo,int hi,
    int t,unsigned id,U step,U*out,U*splout,U*y,Word*error){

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
            words[a]=kk[a]<0?0:load(out+kk[a]);
        }
        #pragma unroll
        for(int a=0;a<B;a++)
            if(kk[a]>=0&&!fresh(words[a],id))pending|=1u<<a;
        const U stamp=clock64();
        while(pending){
            if(clock64()-stamp>1500000000ULL){announce(error,id);break;}
            __nanosleep(78);
            #pragma unroll
            for(int a=0;a<B;a++)
                if(pending&(1u<<a))words[a]=load(out+kk[a]);
            #pragma unroll
            for(int a=0;a<B;a++)
                if(fresh(words[a],id))pending&=~(1u<<a);
        }
        #pragma unroll
        for(int a=0;a<B;a++){
            int k=kk[a];if(k>=0)y[k]=decoded(words[a],splout+k,step,error);
        }
    }
}
template<int N,int Policy,int K>
__device__ __forceinline__ void pass(int i,const U* __restrict__ x,U* __restrict__ y,Region*h,unsigned*q,int rank,
                       int n,int skew,int warm,int late,int weight,int g,const U*shared,int batch51,int order51,int prefix){
    const int t=threadIdx.x,T=blockDim.x;
    U*sequence=reinterpret_cast<U*>(q);
    U step=sequence[i]+1;
    if(step>=(1ULL<<56)){if(!t)announce(h->fault+rank,step);return;}
    const unsigned id=unsigned((step-1)%127)+1;
    const U tag=stamp(id);
    const int packets=n/16;
    int begin=(packets*i/g)*16,end=(packets*(i+1)/g)*16;
    const int span=(end-begin)/16,den=leg(N,weight,N);
    int lo=begin+16*(span*leg(rank,weight,N)/den);
    int hi=begin+16*(span*leg(rank+1,weight,N)/den);
    Word*error=h->fault+rank;
    U*in=(U*)h->inputs[0],*spill=(U*)h[1].inputs[0];
    U*out=(U*)h->output,*splout=(U*)h[1].output;
    __syncthreads();
    if(!t){sequence[i]=step;delay(i*skew);}
    __syncthreads();
    for(int j=begin+t;j<end-hi+lo;j+=T){
       int k=(j<lo)?j:j+hi-lo, idx=k+rank*(WIDTH/8);
       if(k-begin>=prefix*8)write(in+idx,spill+idx,joint::part4<K>(x,shared,k),tag,step);
    }
    __syncthreads();
    if(!t)delay(warm);
    if constexpr(Policy&1)if(t<N&&t!=rank)poll(in+t*(WIDTH/8)+hi-1,id,error);
    __syncthreads();
    for(int k=lo+t;k<hi;k+=T){
        static_assert(N==8);
        U c=seven71(joint::part4<K>(x,shared,k),in,spill,rank,k,id,step,error);
        y[k]=c;write(out+k,splout+k,c,tag,step);
    }
    __syncthreads();
    if(!t)delay(late);
    if constexpr(Policy&2)if(t<N&&t!=rank){
        int until=begin+16*(span*leg(t+1,weight,N)/den);
        poll(out+until-1,id,error);
    }
    __syncthreads();

    #define FETCH51(B) read151<B>(order51,begin,end,lo,hi,t,id,step,out,splout,y,error)
    if(batch51==2){FETCH51(2);}
    else if(batch51==3){FETCH51(3);}
    else if(batch51==4){FETCH51(4);}
    else if(batch51==5){FETCH51(5);}
    else{
        for(int j=begin+t;j<end-hi+lo;j+=T){
            int k=j<lo?j:j+hi-lo;
            U v=poll(out+k,id,error);
            y[k]=decoded(v,splout+k,step,error);
        }
    }
    #undef FETCH51
}

}

#include <cuda/atomic>
#include <cuda_fp8.h>

// Physically repeated data in the ninth stripe is not consumed by
// the short W1 MMAs. Keep all active, non-duplicate 512-byte stripes.
__device__ __forceinline__ void clean185(const WarmList& pack,int nth,int units,const ReadBook18& book){
  __shared__ volatile unsigned keep[256];
  unsigned acc=0;
  const int step=units*4096;
  int j=(nth*256+int(threadIdx.x))*16;
  #pragma unroll 1
  for(int i=0;i<pack.count-pack.unused;i++){
    const int end=pack.span[i].bytes;
    const auto* v=pack.span[i].address;
    #pragma unroll 1
    while(j<end){acc^=hint16(v+j,7);j+=step;}
    j-=end;
  }
  #pragma unroll 1
  for(int i=0;i<book.count;i++){
    unsigned num=unsigned(book.order[i]);if(num>=384u)num=0;
    const auto* panel=book.up+num*1638400u;
    #pragma unroll 1
    while(j<1474560){unsigned x=unsigned(j);acc^=hint16(panel+x+(x/4608u)*512u,7);j+=step;}
    j-=1474560;
    if(i<book.down){
      const auto* panel2=book.dn+num*819200u;
      #pragma unroll 1
      while(j<737280){acc^=hint16(panel2+j,7);j+=step;}
      j-=737280;
    }
  }
  keep[threadIdx.x]=acc;
}

namespace at185 {
using bf=__nv_bfloat16;
using bf2=__nv_bfloat162;
using u=uint32_t;using b=uint8_t;
struct State{
   U* epochs;
   unsigned* arrive;
   U* dst;
   Region* host;
   int rank,group,owner,pace,late,warm,prefix,span;
};
__device__ __forceinline__ int who(int k,int ownership){
   if(ownership==0)return (k/32)&7;
   if(ownership==1)return (k/16)&7;
   int lane=(ownership==2?k/32:k/16)%10;
   return lane==8?0:lane==9?6:lane;
}
__device__ __forceinline__ int index(int k,int m){
    int tile=k/(8*m);
    return (k/8-tile*m)*1280+tile*8+(k&7);
}
__device__ __forceinline__ float4 outer(uint4 a,u x,u y){
    float4 f;
    asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
     : "=f"(f.x),"=f"(f.y),"=f"(f.z),"=f"(f.w)
     : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(x),"r"(y),"f"(0.f));
    return f;
}
__device__ __forceinline__ u exponent(uint2 a,uint2 b){
    const u k=0x7fff7fffu;
    u p=__vmaxu2(a.x&k,a.y&k);
    u q=__vmaxu2(b.x&k,b.y&k);
    u both=__vmaxu2(p,q);
    u z=max(both&65535u,both>>16);
    z=max(z,__shfl_xor_sync(0xffffffffu,z,1));
    z=max(z,__shfl_xor_sync(0xffffffffu,z,2));
    return max(113u,((z+31u)>>7))-8;
}
template<int V>__device__ __forceinline__ u cvt(u x,u exp){
    float2 f;
    if constexpr(V&4){
        bf2 t=*reinterpret_cast<bf2*>(&x);
        u k=((254u-exp)<<7)*65537u;
        bf2 mult=*reinterpret_cast<bf2*>(&k);
        f=__bfloat1622float2(__hmul2(t,mult));
    }else{
        const float inv=__uint_as_float((254u-exp)<<23);
        f.x=__uint_as_float(x<<16)*inv;
        f.y=__uint_as_float(x&0xffff0000u)*inv;
    }
    return (u)__nv_cvt_float2_to_fp8x2(f,__NV_SATFINITE,__NV_E4M3);
}
template<int V>__device__ __forceinline__ u quant(uint2 a,u exp){
    return cvt<V>(a.x,exp)|(cvt<V>(a.y,exp)<<16);
}
template<int V>__device__ __forceinline__ void apply(float4&acc,float4 dot,u w,u e,u f){
    // A valid scale pair yields a normal power of 2 on the whole
    // activation exponent range [105,248]. No special case is omitted.
    float sx,sy;
    if constexpr(V&2){
        sx=__uint_as_float(((w+e)-127u)<<23);
        sy=__uint_as_float(((w+f)-127u)<<23);
    }else{
        sx=exp2f(float(int(w+e)-254));
        sy=exp2f(float(int(w+f)-254));
    }
    acc.x+=dot.x*sx;
    acc.y+=dot.y*sy;
    acc.z+=dot.z*sx;
    acc.w+=dot.w*sy;
}
template<int S,int V>
__device__ __forceinline__ void emit(float4 acc,float*temp,int t,int warp,int lane,int n,int m,int tile,bf*y){
    temp[warp*128+lane]=acc.x;temp[warp*128+lane+32]=acc.y;
    temp[warp*128+lane+64]=acc.z;temp[warp*128+lane+96]=acc.w;
    __syncthreads();
    if(t<128){
        const int r=(V&1)?t/16:2*(lane&3)+((t>>5)&1);
        const int col=(V&1)?(t&15):(lane>>2)+(t>>6)*8;
        const int slot=(V&1)?((t&7)*4+(r>>1)+(r&1)*32+(t&8)*8):t;
        float total=0.f;
        #pragma unroll
        for(int i=0;i<S;i++)total+=temp[128*i+slot];
        if(r<m)y[r*n+tile*16+col]=__float2bfloat16_rn(total);
    }
}
// V controls final store, scale calculation, X multiply and 2-column tile.
// Duplicate FMAs are independent. Each sum follows the original warp order.
template<int S,int K,int V,int Thin,int Batch>
__global__ __launch_bounds__(32*S,1)
void layer(const bf*__restrict__ x,const uint4*__restrict__ w,const b*__restrict__ scales,
           bf*__restrict__ y,int m,int n,State ctx,WarmList table,ReadBook18 pre){

    const int block=blockIdx.x;
    const int pivot=ctx.group; // warm insertion before this output tile
    if(block>=pivot&&block<pivot+ctx.warm){
        if constexpr(Thin)clean185(table,block-pivot,ctx.warm,pre);
        else history_read(table,block-pivot,ctx.warm,pre);
        return;
    }
    const int task=block-(block>=pivot?ctx.warm:0);
    if(task>=160){
       const int i=task-160;
       if(i>=m)return;
       if(!threadIdx.x){
           cuda::atomic_ref<unsigned,cuda::thread_scope_device> gate(ctx.arrive[0]);
           U start=clock64();
           unsigned tag=(unsigned(ctx.epochs[i])+1u)*160u;
           while(gate.load(cuda::memory_order_acquire)!=tag){
              if(clock64()-start>1500000000ULL){announce(ctx.host->fault+ctx.rank,tag);break;}
              __nanosleep(64);
           }
       }
       __syncthreads();
       headed185::pass<8,0,0>(i,reinterpret_cast<const U*>(y),ctx.dst,ctx.host,(unsigned*)ctx.epochs,ctx.rank,m*1280,
              ctx.pace,ctx.owner,ctx.late,2,m,nullptr,Batch?Batch:(m==4?5:3),1,ctx.prefix);
       return;
    }
    constexpr int KB=K/32;
    constexpr bool dual=(V&8)!=0;
    const int t=threadIdx.x,lane=t&31,warp=t>>5,row=lane>>2,col=lane&3;
    const int tile=task*(dual?2:1);
    auto f=make_float4(0,0,0,0),g=make_float4(0,0,0,0);
    #pragma unroll
    for(int j=0;j<(KB+S-1)/S;j++){
        const int p=j*S+warp;
        if(p<KB){
            uint4 a=w[(tile*KB+p)*32+lane],alt{};
            if constexpr(dual)alt=w[((tile+1)*KB+p)*32+lane];
            u scale=(V&16)?scales[(tile*KB+p)*16]:scales[(tile*KB+p)*16+row*2];
            u scale2=0;
            if constexpr(dual){
                if constexpr(V&32)scale2=scale;
                else scale2=scales[((tile+1)*KB+p)*16];
            }
            uint2 u0{},u1{};
            if(row<m){
                auto src=(const uint2*)(x+row*K+p*32)+col;
                u0=src[0];u1=src[4];
            }
            u e=exponent(u0,u1);
            u lo=__shfl_sync(0xffffffffu,e,col*8),hi=__shfl_sync(0xffffffffu,e,col*8+4);
            u a0=quant<V>(u0,e),a1=quant<V>(u1,e);
            apply<V>(f,outer(a,a0,a1),scale,lo,hi);
            if constexpr(dual)apply<V>(g,outer(alt,a0,a1),scale2,lo,hi);
        }
    }
    __shared__ float temp[S*128];
    emit<S,V>(f,temp,t,warp,lane,n,m,tile,y);
    if constexpr(dual){
        __syncthreads();
        emit<S,V>(g,temp,t,warp,lane,n,m,tile+1,y);
    }

    __syncthreads();

    static_assert(dual && S==8 && K==1024);
    const int span=ctx.span;
    const int cluster=task/span;
    const int initial=cluster*span;
    __shared__ int combine557;
    if(!t){
        cuda::atomic_ref<unsigned,cuda::thread_scope_device> ready(ctx.arrive[1+cluster]);
        unsigned prior=ready.fetch_add(1u,cuda::memory_order_acq_rel);
        combine557=(prior+1u==unsigned(span));
        if(combine557)ready.store(0u,cuda::memory_order_release);
    }
    __syncthreads();
    if(!combine557)return;
    if(initial<ctx.prefix){
        int width=span*8;
        int lo=128*leg(ctx.rank,2,8),hi=128*leg(ctx.rank+1,2,8);
        int col=initial*8;
        // Share a common epoch only after the row owners have reached
        // the same complete generation. Read each row's own epoch here.
        for(int at=t;at<m*width;at+=256){
            int r=at/width;
            int column=col+(at-r*width);
            if(column<lo||column>=hi){
                U seq=ctx.epochs[r]+1;
                int k=r*1280+column;
                auto stamp=ticket22::stamp(unsigned((seq-1)%127)+1);
                ticket22::write((U*)ctx.host->inputs[ctx.rank]+k,(U*)ctx.host[1].inputs[ctx.rank]+k,
                    reinterpret_cast<const U*>(y)[k],stamp,seq);
            }
        }
    }
    __syncthreads();
    if(!t){
        cuda::atomic_ref<unsigned,cuda::thread_scope_device> gate(ctx.arrive[0]);
        gate.fetch_add(unsigned(span),cuda::memory_order_acq_rel);
    }
}
}

#include <stdint.h>
static_assert(sizeof(U)==8 && sizeof(WarmList)==136 && sizeof(ReadBook18)==40);
extern "C" __attribute__((visibility("default"))) int room557(){return int(sizeof(Region));}
extern "C" __attribute__((visibility("default"))) int forecast557(const __nv_bfloat16*x,const uint4*w,const unsigned char*sc,
       __nv_bfloat16*raw,U*result,Region*host,U*epochs,unsigned*issued,
       const WarmList*table,const ReadBook18*book,int rank,int m,int warm,cudaStream_t stream,int group,int code,int timing){
    if((group!=16&&group!=20&&group!=32&&group!=40)||unsigned(code)>2||unsigned(timing)>2)return -60;
    const int count=code==0?0:(code==1?(80/group)*group:160);
    const int owner=timing==0?700:timing==1?350:0;
    const int pace=timing==0?1050:timing==1?700:350;
    if(!x||!w||!sc||!raw||!result||!host||!epochs||!issued||!table||!book)return -41;
    if(m<4||m>6||rank<0||rank>7||warm!=128)return -42;
    if(((uintptr_t(x)|uintptr_t(result)|uintptr_t(raw)|uintptr_t(epochs))&7u)||
       ((uintptr_t(w)|uintptr_t(sc))&15u)||(uintptr_t(issued)&3u)||
       (uintptr_t(host)&127u)||reinterpret_cast<void*>(raw)==reinterpret_cast<void*>(result))return -43;
    if(!valid18(*book)||book->count!=5||book->down!=5||!admissible(*table)||
         table->count-table->unused!=5||table->unused<0||table->unused>3)return -44;
    int sizes[5]={384*5120*2,5120*576,288*5120,5120*576/32,288*5120/32};
    for(int i=0;i<5;i++)if(table->span[i].bytes!=sizes[i])return -45;
    if(m==4){
        at185::State cfg{epochs,issued,result,host,rank,164,owner,pace,620,160,count,group};
        at185::layer<8,1024,58,1,0><<<160+4+160,256,0,stream>>>(x,w,sc,raw,m,5120,cfg,*table,*book);
        return int(cudaPeekAtLastError());
    }
    at151::State cfg{epochs,issued,result,host,rank,160,owner,pace,620,warm,count,group};
    at151::layer<8,1024,58><<<160+m+warm,256,0,stream>>>(x,w,sc,raw,m,5120,cfg,*table,*book);
    return int(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default"))) int roomBlocks557(int m){
    if(m!=4&&m!=5&&m!=6)return -1;
    int blk=0,i=0;cudaDeviceProp prop{};
    if(cudaGetDevice(&i)!=cudaSuccess||cudaGetDeviceProperties(&prop,i)!=cudaSuccess||prop.major!=8||prop.minor!=9)return -2;
    auto code=m==4?cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blk,at185::layer<8,1024,58,1,0>,256,0)
            :cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blk,at151::layer<8,1024,58>,256,0);
    if(code!=cudaSuccess)return -3;
    return blk*prop.multiProcessorCount;
}
