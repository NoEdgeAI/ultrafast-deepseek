
#include <cuda/atomic>
#include <cuda_fp8.h>
namespace at146 {
using bf=__nv_bfloat16;
using bf2=__nv_bfloat162;
using u=uint32_t;using b=uint8_t;
struct State{
   U* epochs;
   unsigned* arrive;
   U* dst;
   Region* host;
   int rank,group,owner,pace,late,warm;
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
    if(blockIdx.x>=160){
        if(ctx.warm)history_read(table,blockIdx.x-160,ctx.warm,pre);
        return;
    }
    constexpr int KB=K/32;
    constexpr bool dual=(V&8)!=0;
    const int t=threadIdx.x,lane=t&31,warp=t>>5,row=lane>>2,col=lane&3;
    const int tile=blockIdx.x*(dual?2:1);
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
    int block=blockIdx.x;
    U gen;
    if(!t)ctx.epochs[block]+=1;
    __syncthreads();
    // Cache gen collectively. All lanes agree even for the tag rollover.
    gen=ctx.epochs[block];
    unsigned id=(gen-1)%127+1;
    U stamp=ticket22::stamp(id);
    Region*h=ctx.host;
    int rank=ctx.rank;
    Word*error=h->fault+rank;
    auto*local=reinterpret_cast<const U*>(y);
    if(t<8*m){
        int k=block*8*m+t;
        U val=local[(t/8)*1280+block*8+(t&7)];
        ticket22::write((U*)h->inputs[rank]+k,(U*)h[1].inputs[rank]+k,val,stamp,gen);
    }
    __shared__ unsigned finish;
    unsigned stripe=block/ctx.group;
    __syncthreads();
    if(!t){
        cuda::atomic_ref<unsigned,cuda::thread_scope_device> flag(ctx.arrive[stripe]);
        unsigned prior=flag.fetch_add(1u,cuda::memory_order_acq_rel);
        finish=prior+1==ctx.group;
        if(prior>=ctx.group)announce(error,gen);
        if(finish)flag.store(0,cuda::memory_order_release);
    }
    __syncthreads();
    if(!finish)return;
    // At most 40 CTAs can wait. Every local contribution in this group
    // has already been released; graph boundaries are the reuse fence.
    int first=stripe*ctx.group*8*m,stop=first+ctx.group*8*m;
    if(ctx.pace)sweep22::delay(ctx.pace);
    for(int k=first+t;k<stop;k+=256){
        if(who(k,ctx.owner)!=rank)continue;
        U v[8];unsigned retry=0;
        #pragma unroll
        for(int d=0;d<8;d++){
           if(d==rank){v[d]=local[index(k,m)];continue;}
           v[d]=sweep22::load((U*)h->inputs[d]+k);
           retry|=unsigned(!ticket22::fresh(v[d],id))<<d;
        }
        U started=clock64();
        while(retry){
            if(clock64()-started>1500000000ULL){announce(error,gen);break;}
            __nanosleep(72);
            #pragma unroll
            for(int d=0;d<8;d++)if(retry&(1u<<d)){
                v[d]=sweep22::load((U*)h->inputs[d]+k);
                if(ticket22::fresh(v[d],id))retry&=~(1u<<d);
            }
        }
        #pragma unroll
        for(int d=0;d<8;d++)if(d!=rank)v[d]=ticket22::decoded(v[d],(U*)h[1].inputs[d]+k,gen,error);
        U val=ticket22::fsum<8>(v);
        ctx.dst[index(k,m)]=val;
        ticket22::write((U*)h->output+k,(U*)h[1].output+k,val,stamp,gen);
    }
    __syncthreads();
    if(ctx.late)sweep22::delay(ctx.late);
    int kk[4];U values[4];unsigned pending=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        int k=first+t+j*256;
        if(k>=stop||who(k,ctx.owner)==rank){kk[j]=-1;values[j]=0;}
        else {kk[j]=k;values[j]=sweep22::load((U*)h->output+k);}
    }
    #pragma unroll
    for(int j=0;j<4;j++)if(kk[j]>=0&&!ticket22::fresh(values[j],id))pending|=1u<<j;
    U start=clock64();
    while(pending){
       if(clock64()-start>1500000000ULL){announce(error,gen);break;}
       __nanosleep(76);
       #pragma unroll
       for(int j=0;j<4;j++)if(pending&(1u<<j)){
          values[j]=sweep22::load((U*)h->output+kk[j]);
          if(ticket22::fresh(values[j],id))pending&=~(1u<<j);
       }
    }
    #pragma unroll
    for(int j=0;j<4;j++)if(kk[j]>=0)ctx.dst[index(kk[j],m)]=ticket22::decoded(values[j],(U*)h[1].output+kk[j],gen,error);
}
}
