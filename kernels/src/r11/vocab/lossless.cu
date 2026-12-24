// BF16 LM-head bit packing for the exact observed exponent interval [96,127].
// Low 12 bits and the sign bit are free. Bits 12..14 must always be 011.
// Check every element and certify a bit-exact round trip before any timing.
#include "engine.cuh"
#include <cstdint>
constexpr unsigned PAIR=0x00ff00ff, NIBBLES=0x000f000f, SG=0x80008000u, FIXED=0x30003000u;
struct alignas(32) Packet {
    uint2 low[32];
    unsigned top[32];
    unsigned char sign[32];
};
static_assert(sizeof(Packet)==416);
__device__ __forceinline__ void store(Packet*p,int lane,uint4 a){
    unsigned u[4]={a.x,a.y,a.z,a.w};
    p->low[lane]=make_uint2((u[0]&PAIR)|((u[1]&PAIR)<<8),(u[2]&PAIR)|((u[3]&PAIR)<<8));
    unsigned z=0,mask=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        z|=((u[j]>>8)&NIBBLES)<<(j*4);
        mask|=((u[j]>>15)&1)<<j;
        mask|=(u[j]>>31)<<(j+4);
    }
    p->top[lane]=z;
    p->sign[lane]=mask;
}
__device__ __forceinline__ uint4 unpack(const Packet* p,int lane){
    auto x=p->low[lane];
    unsigned a=p->top[lane];
    unsigned s=unsigned(p->sign[lane])*0x1001u;
    uint4 v;
    #pragma unroll
    for(int j=0;j<4;j++){
        unsigned low=((j>1?x.y:x.x)>>((j&1)*8))&PAIR;
        unsigned exp=((a>>(4*j))&NIBBLES)<<8;
        unsigned sign=(s<<(15-j))&SG;
        reinterpret_cast<unsigned*>(&v)[j]=low|exp|FIXED|sign;
    }
    return v;
}
__global__ void prep(const unsigned*__restrict__ src,Packet*dst,unsigned*err){
    int q=blockIdx.x*blockDim.x+threadIdx.x,packet=q>>5,lane=q&31;
    int k=packet%320,tile=packet/320,g=lane/4,t=lane&3;
    const unsigned* row=src+(tile*16+g)*2560+k*8+t;
    uint4 v=make_uint4(row[0],row[20480],row[4],row[20484]);
    if((v.x&0x70007000u)!=FIXED||(v.y&0x70007000u)!=FIXED||(v.z&0x70007000u)!=FIXED||(v.w&0x70007000u)!=FIXED){
        atomicAdd(err,1u);
    }
    store(dst+packet,lane,v);
}
__global__ void compare(const unsigned*__restrict__ src,const Packet*packed,unsigned*err){
    int q=blockIdx.x*blockDim.x+threadIdx.x,packet=q>>5,lane=q&31;
    int k=packet%320,tile=packet/320,g=lane/4,t=lane&3;
    const unsigned* row=src+(tile*16+g)*2560+k*8+t;
    uint4 v=unpack(packed+packet,lane);
    if(v.x!=row[0]||v.y!=row[20480]||v.z!=row[4]||v.w!=row[20484])atomicAdd(err+1,1u);
}
extern "C" int prepare_head(const unsigned*src,Packet*dst,unsigned*err,int n,cudaStream_t st){
    if(!src||!dst||!err||n>16384||n<16||n%16||uintptr_t(dst)%128)return -71;
    prep<<<n/16*80,128,0,st>>>(src,dst,err);
    compare<<<n/16*80,128,0,st>>>(src,dst,err);
    return int(cudaPeekAtLastError());
}
template<int UNROLL,int NW,bool PREFETCH>
__global__ __launch_bounds__(32*NW)
void head13(const unsigned*__restrict__ x,const Packet*__restrict__ packed,BF*__restrict__ y,int m,int n){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    int tile=blockIdx.x*NW+threadIdx.x/32;
    int r=t*2,col=tile*16+g;
    float4 sum={};
    if(tile<n/16){
        const Packet*row=packed+tile*320;
        const unsigned*src=x+(g<m?g:0)*2560+t;
        #pragma unroll UNROLL
        for(int j=0;j<320;j++){
            if constexpr(PREFETCH){
                if(j+24<320&&lane<4)asm volatile("prefetch.global.L2 [%0];"::"l"((const char*)(row+j+24)+lane*128));
            }
            uint4 a=unpack(row+j,lane);
            uint2 v=make_uint2(src[j*8],src[j*8+4]);
            sum=product(a,v,sum);
        }
    }
    if(r<m){y[r*16384+col]=__float2bfloat16_rn(sum.x);y[r*16384+col+8]=__float2bfloat16_rn(sum.z);}
    if(r+1<m){y[(r+1)*16384+col]=__float2bfloat16_rn(sum.y);y[(r+1)*16384+col+8]=__float2bfloat16_rn(sum.w);}
}
extern "C" int exact_head(const unsigned*x,const Packet*q,BF*y,int m,int n,int mode,cudaStream_t st){
    if(m<1||m>8||n%16||n>16384||n<1||!x||!q||!y)return -72;
    #define SEND(J,U,W,P) case J:head13<U,W,P><<<1024/W,32*W,0,st>>>(x,q,y,m,n);break
    switch(mode){
        SEND(1,4,1,false);SEND(2,8,1,false);SEND(3,16,1,false);SEND(4,32,1,false);
        SEND(5,8,2,false);SEND(6,16,2,false);SEND(7,16,4,false);
        SEND(8,8,1,true);SEND(9,16,1,true);SEND(10,32,1,true);
        default:return -73;
    }
    #undef SEND
    return int(cudaPeekAtLastError());
}
