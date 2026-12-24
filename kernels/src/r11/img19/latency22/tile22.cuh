#include "combined.cuh"
#include <cuda_fp8.h>
namespace tile22 {
struct Mailbox {
  Region* host;
  U* seq;
  int rank;
  int bands;
  int ratio;
  int pace;
};
__device__ __forceinline__ float4 outer(uint4 a,uint32_t b0,uint32_t b1) {
    float4 d;float z=0.f;
    asm volatile(
     "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
     : "=f"(d.x),"=f"(d.y),"=f"(d.z),"=f"(d.w)
     : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1),"f"(z));
    return d;
}
__device__ __forceinline__ float scale32(int a,int b){
    return exp2f(float(a+b-254));
}

// Construct the normal interval. The reference CUDA exp2f can differ
// at exponent -127, so always keep that routine outside normal range.
__device__ __forceinline__ float e8pow(int a,int b) {
    int e=a+b-127;
    unsigned normal=(unsigned)e<<23;
    if((unsigned)(e-1)<254u)return __uint_as_float(normal);
    return scale32(a,b);
}
template<int Mode>
__device__ __forceinline__ float scaleop(int a,int b) {
    if constexpr(Mode&1) return e8pow(a,b);
    return scale32(a,b);
}
template<int SPLITS,int KB,bool INLINEQ,int Delivery,int Mode>
__global__ __launch_bounds__(SPLITS*32,1)
void projection(const uint8_t* __restrict__ x,const uint8_t* __restrict__ xs,
          const uint4* __restrict__ weight,const uint16_t* __restrict__ ws,
          __nv_bfloat16* __restrict__ output,int m,int n,Mailbox box) {
    const int t=threadIdx.x,warp=t>>5,lane=t&31;
    const int group=lane>>2,tid=lane&3;
    const int bid=blockIdx.x;
    const int tile=(Delivery&2)?(bid%box.bands)*(320/box.bands)+bid/box.bands:bid;
    float4 acc=make_float4(0,0,0,0);
    const int col=tid*2;
    const int row=group;
    const uint4* w=weight+tile*KB*32+lane;
    const uint16_t* s=ws+tile*KB*8+group;
    #pragma unroll
    for(int i=0;i<(KB+SPLITS-1)/SPLITS;i++){
        int k=warp+i*SPLITS;
        if(k<KB){
            uint4 a=w[k*32];int scale_a=s[k*8];
            uint32_t b0,b1;int b2,b3;
            if(INLINEQ){
                const auto* src=(const uint2*)((const __nv_bfloat16*)x+row*KB*32+k*32)+tid;
                uint2 b[2]={make_uint2(0,0),make_uint2(0,0)};
                if(row<m){b[0]=src[0];b[1]=src[4];}
                unsigned maxmag=0;
                if constexpr(Mode&2) {
                    unsigned p=__vmaxu2(b[0].x&0x7fff7fffu,b[0].y&0x7fff7fffu);
                    unsigned q=__vmaxu2(b[1].x&0x7fff7fffu,b[1].y&0x7fff7fffu);
                    unsigned both=__vmaxu2(p,q);
                    maxmag=max(both&0x7fffu,both>>16);
                } else {
                    #pragma unroll
                    for(int j=0;j<8;j++)maxmag=max(maxmag,unsigned(reinterpret_cast<unsigned short*>(b)[j])&0x7fffu);
                }
                maxmag=max(maxmag,__shfl_xor_sync(0xffffffffu,maxmag,1));
                maxmag=max(maxmag,__shfl_xor_sync(0xffffffffu,maxmag,2));
                // For BF16, ceil(log2(amax/448)) is a comparison at 1.75.
                // ceil(log2(1e-4/448)) == -22.
                int se=max(105,int(maxmag>>7)-8+int((maxmag&127)>96));
                b2=__shfl_sync(0xffffffffu,se,tid*8);
                b3=__shfl_sync(0xffffffffu,se,tid*8+4);
                float inverse=__int_as_float((254-se)<<23);
                unsigned short v[4];
                #pragma unroll
                for(int j=0;j<4;j++){
                    float2 pair=__bfloat1622float2(reinterpret_cast<__nv_bfloat162*>(b)[j]);
                    pair.x*=inverse;pair.y*=inverse;
                    v[j]=__nv_cvt_float2_to_fp8x2(pair,__NV_SATFINITE,__NV_E4M3);
                }
                b0=unsigned(v[0])|(unsigned(v[1])<<16);
                b1=unsigned(v[2])|(unsigned(v[3])<<16);
            }else{
            const uint32_t* src=(const uint32_t*)(x+row*KB*32+k*32)+tid;
            b0=row<m?src[0]:0;b1=row<m?src[4]:0;
            b2=col<m?xs[col*KB+k]:127;
            b3=col+1<m?xs[(col+1)*KB+k]:127;
            }
            float4 dot=outer(a,b0,b1);
            int a0=scale_a&255, a1=scale_a>>8;
            acc.x+=dot.x*scaleop<Mode>(a0,b2);
            acc.y+=dot.y*scaleop<Mode>(a0,b3);
            acc.z+=dot.z*scaleop<Mode>(a1,b2);
            acc.w+=dot.w*scaleop<Mode>(a1,b3);
        }
    }
    __shared__ float tmp[SPLITS][128];
    __shared__ unsigned short words[128];
    tmp[warp][lane]=acc.x;tmp[warp][lane+32]=acc.y;
    tmp[warp][lane+64]=acc.z;tmp[warp][lane+96]=acc.w;
    __syncthreads();
    if(t<128){
        int r=t/16;
        int off=tile*16+(t%16);
        int slot=(t%8)*4+(r>>1)+(r&1)*32+(t&8)*8;
        float sum=0.f;
        #pragma unroll
        for(int i=0;i<SPLITS;i++)sum=__fadd_rn(sum,tmp[i][slot]);
        unsigned short raw=__bfloat16_as_ushort(__float2bfloat16_rn(sum));
        if(r<m)output[r*n+off]=__ushort_as_bfloat16(raw);
        if constexpr(Delivery&1)words[t]=raw;
        else{
           unsigned lo=raw;
           unsigned hi=__shfl_down_sync(0xffffffffu,lo,1);
           unsigned u=lo|(hi<<16),v=__shfl_down_sync(0xffffffffu,u,2);
           if(r<m&&(t&3)==0){
              int pos=tile*4*m+(t>>2),rank=box.rank;
              U step=box.seq[0]+1;
              U tag=ticket22::stamp(unsigned((step-1)%127)+1);
              ticket22::write((U*)box.host[0].inputs[rank]+pos,(U*)box.host[1].inputs[rank]+pos,
                      U(u)|(U(v)<<32),tag,step);
           }
        }
    }
    if constexpr(Delivery&1){
        __syncthreads();
        if(t<4*m){
           int pos=tile*4*m+t,rank=box.rank;
           U step=box.seq[0]+1;
           U tag=ticket22::stamp(unsigned((step-1)%127)+1);
           U q=0;
           #pragma unroll
           for(int j=0;j<4;j++)q|=U(words[t*4+j])<<(16*j);
           ticket22::write((U*)box.host[0].inputs[rank]+pos,(U*)box.host[1].inputs[rank]+pos,q,tag,step);
        }
    }
}
__device__ __forceinline__ int natural(int q,int m){
    int tile=q/(4*m);
    return (tile<<2)+(q&3)+1280*((q-4*m*tile)>>2);
}
__global__ void finish(const U*__restrict__ local,U*__restrict__ y,int m,Mailbox b,
                WarmList table,ReadBook18 book){
    const int t=threadIdx.x,i=blockIdx.x,T=blockDim.x;
    if(i>=b.bands){
        history_read(table,i-b.bands,gridDim.x-b.bands,book);
        return;
    }
    Region* h=b.host;
    U step=b.seq[i]+1;
    int rank=b.rank;
    if(step>=(1ULL<<56)){if(!t)announce(h->fault+rank,step);asm volatile("trap;");}
    unsigned id=unsigned((step-1)%127)+1;
    U tag=ticket22::stamp(id);
    int stripe=320/b.bands;
    int pitch=4*m;
    int first=stripe*i*pitch,stop=first+stripe*pitch;
    int at=stripe/leg(8,b.ratio,8)*pitch;
    int lo=first+at*leg(rank,b.ratio,8),hi=first+at*leg(rank+1,b.ratio,8);
    Word*err=h->fault+rank;
    __syncthreads();
    if(!t){b.seq[i]=step;sweep22::delay(b.pace*i);}
    __syncthreads();
    for(int k=lo+t;k<hi;k+=T){
       U a[8];unsigned retry=0;
       #pragma unroll
       for(int j=0;j<8;j++){
          if(j==rank){a[j]=local[natural(k,m)];continue;}
          a[j]=sweep22::load((U*)h[0].inputs[j]+k);
          retry|=unsigned(!ticket22::fresh(a[j],id))<<j;
       }
       U start=clock64();
       while(retry){
          if(clock64()-start>1500000000ULL){announce(err,id);asm volatile("trap;");}
          __nanosleep(71);
          #pragma unroll
          for(int j=0;j<8;j++)if(retry&(1u<<j)){
             a[j]=sweep22::load((U*)h[0].inputs[j]+k);
             if(ticket22::fresh(a[j],id))retry&=~(1u<<j);
          }
       }
       #pragma unroll
       for(int j=0;j<8;j++)if(j!=rank)a[j]=ticket22::decoded(a[j],(U*)h[1].inputs[j]+k,step,err);
       U merged=ticket22::fsum<8>(a);y[natural(k,m)]=merged;
       ticket22::write((U*)h[0].output+k,(U*)h[1].output+k,merged,tag,step);
    }
    __syncthreads();
    if(!t)sweep22::delay(610);
    __syncthreads();
    for(int j=first+t;j<stop-hi+lo;j+=T){
        int k=j<lo?j:j+hi-lo;
        U value=ticket22::poll((U*)h[0].output+k,id,err);
        y[natural(k,m)]=ticket22::decoded(value,(U*)h[1].output+k,step,err);
    }
}
static int send(const void*x,const void*w,const void*ws,void*raw,int m,int delivery,Mailbox box,cudaStream_t s){
    if(m<4||m>8||!box.seq||!box.host||box.rank<0||box.rank>=8)return -11;
    if(box.bands<1||box.bands>16||(box.ratio!=1&&box.ratio!=2)||320%(box.bands*(box.ratio==1?8:10)))return -12;
    #define TO22(V) case V:projection<8,32,true,V,2><<<320,256,0,s>>>((const uint8_t*)x,nullptr,(const uint4*)w,(const uint16_t*)ws,(__nv_bfloat16*)raw,m,5120,box);break
    switch(delivery){TO22(0);TO22(1);TO22(2);TO22(3);default:return -13;}
    #undef TO22
    return int(cudaPeekAtLastError());
}
}

