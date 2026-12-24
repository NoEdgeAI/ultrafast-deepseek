#include "wire371.cuh"
namespace wire371 {
template<int Bands>
__device__ __forceinline__ void exchange(int i,const U* x,U* y,Region* host,
                                            U* epoch,int rank,int skew,int warm,int late,int weight) {
    int t=threadIdx.x;
    U step=epoch[i]+1;
    U tag=stamp(step);
    constexpr int piece=rowWords/Bands;
    static_assert(160%Bands==0 && piece%16==0);
    int row=i%Bands,token=i/Bands;
    int offset=token*rowWords+row*piece;
    int lo=16*((80/Bands)*leg(rank,weight,8)/leg(8,weight,8));
    int hi=16*((80/Bands)*leg(rank+1,weight,8)/leg(8,weight,8));
    int rest=piece+lo-hi;
    U* sends=reinterpret_cast<U*>(host->inputs[0])+offset;
    U* spills=reinterpret_cast<U*>(host[1].inputs[0])+offset;
    U* dest=reinterpret_cast<U*>(host->output)+offset;
    U* wideDest=reinterpret_cast<U*>(host[1].output)+offset;
    Word* fault=host->fault+rank;
    __syncthreads();
    if(!t) {
        epoch[i]=step;
        delay((token*Bands+row)*skew);
    }
    __syncthreads();
    if constexpr(Bands>=1) {
        for(int j=t;j<rest;j+=256) {
            int col=j<lo?j:j+hi-lo;
            int off=col+rank*pitch;
            send(sends+off,spills+off,x[offset+col],tag,step);
        }
        __syncthreads();
    }
    if (!t) delay(warm);
    __syncthreads();
    for(int col=lo+t;col<hi;col+=256) {
        int address[7];
        U words[7], v[8];
        #pragma unroll
        for(int r=0;r<7;r++)address[r]=col+(r+(r>=rank))*pitch;
        receive(sends,address,words,tag,fault);
        #pragma unroll
        for(int r=0;r<7;r++)words[r]=decode(words[r],spills+address[r],step,fault);
        U local=x[offset+col];
        #pragma unroll
        for(int r=0;r<8;r++) {
            if(r==0)v[r]=rank==0?local:words[0];
            else if(r==7)v[r]=rank==7?local:words[6];
            else v[r]=r==rank?local:(rank<r?words[r-1]:words[r]);
        }
        auto sum=ticket22::fsum<8>(v);
        y[offset+col]=sum;
        send(dest+col,wideDest+col,sum,tag,step);
    }
    __syncthreads();
    if(!t)delay(late);
    __syncthreads();
    constexpr int slots=(piece+255)/256;
    int keys[slots];
    U packet[slots];
    #pragma unroll
    for (int j=0;j<slots;j++) {
        int pos=(slots-1-j)*256+t;
        keys[j]=pos>=rest ? -1 : (pos<lo?pos:pos+hi-lo);
    }
    receive(dest,keys,packet,tag,fault);
    #pragma unroll
    for (int j=0;j<slots;j++) {
        int k=keys[j];
        if(k>=0)y[offset+k]=decode(packet[j],wideDest+k,step,fault);
    }
}
}

#include <cuda/atomic>
#include <cuda_fp8.h>

// Physically repeated data in the ninth stripe is not consumed by
// the short W1 MMAs. Keep all active, non-duplicate 512-byte stripes.
__device__ __forceinline__ void warm382(const WarmList& pack,int nth,int units,const ReadBook18& book){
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

namespace at382 {
using bf=__nv_bfloat16;
using bf2=__nv_bfloat162;
using u=uint32_t;using b=uint8_t;
struct State{
   U* epochs;
   unsigned* arrive;
   U* dst;
   Region* host;
   int rank,group,owner,pace,late,warm,weight,skip,receivers,striped;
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
template<int S,int K,int V,int Thin,int Bands>
__global__ __launch_bounds__(32*S,1)
void layer(const bf*__restrict__ x,const uint4*__restrict__ w,const b*__restrict__ scales,
           bf*__restrict__ y,int m,int n,State ctx,WarmList table,ReadBook18 pre){

    const int block=blockIdx.x;
    const int pivot=ctx.group; // warm insertion before this output tile
    if(block>=pivot&&block<pivot+ctx.warm){
        if constexpr(Thin)warm382(table,block-pivot,ctx.warm,pre);
        else history_read(table,block-pivot,ctx.warm,pre);
        return;
    }
    const int slot=block-(block>=pivot?ctx.warm:0);
    constexpr int width=160/Bands;
    // Interleave one set of row consumers after every producer group.
    int stage=slot/(width+m);
    int within=slot-stage*(width+m);
    if(within>=width){
       int i=(within-width)*Bands+stage;
       if(!threadIdx.x){
           cuda::atomic_ref<unsigned,cuda::thread_scope_device> gate(ctx.arrive[stage]);
           U start=clock64();
           unsigned tag=(unsigned(ctx.epochs[i])+1u)*160u;
           while(gate.load(cuda::memory_order_acquire)!=tag){
              if(clock64()-start>1500000000ULL){announce(ctx.host->fault+ctx.rank,tag);break;}
              __nanosleep(64);
           }
       }
       __syncthreads();
       wire371::exchange<Bands>(i,reinterpret_cast<const U*>(y),ctx.dst,ctx.host,ctx.epochs,
               ctx.rank,ctx.pace,ctx.owner,ctx.late,ctx.weight);
       return;
    }
    const int task=stage*width+within;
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

    if(!t){
       cuda::atomic_ref<unsigned,cuda::thread_scope_device> gate(ctx.arrive[stage]);
       gate.fetch_add(Bands,cuda::memory_order_acq_rel);
    }
}
}
