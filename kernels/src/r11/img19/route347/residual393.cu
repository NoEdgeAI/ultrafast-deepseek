#include <cuda_runtime.h>
#include <cstdint>
// Transport arbitrary BF16 bit strings without changing any arithmetic.
// Four threads share an exponent origin for 32 values. On range overflow
// they store the missing four bits per value in a disjoint mapped plane.
namespace span384 {
constexpr unsigned sign = 0x80008000u;
constexpr unsigned field = 0x07ff07ffu;

__device__ __forceinline__ unsigned peak(unsigned pair) {
    return max(pair&0x7fffu,(pair>>16)&0x7fffu);
}
__device__ __forceinline__ unsigned delta(unsigned pair,unsigned offset) {
    unsigned lo=pair&0x7fff,hi=(pair>>16)&0x7fff;
    return (lo ? lo-offset : 0u) | ((hi ? hi-offset : 0u)<<16);
}
__device__ __forceinline__ bool escapes(unsigned pair,unsigned offset) {
    unsigned lo=pair&0x7fff,hi=(pair>>16)&0x7fff;
    return (lo && lo<=offset) || (hi && hi<=offset);
}
__device__ __forceinline__ unsigned trailer(unsigned pair) {
    return ((pair>>11)&15u)|((pair>>23)&240u);
}

__device__ __forceinline__ unsigned restore(unsigned q,unsigned offset) {
    unsigned lo=q&2047u, hi=(q>>16)&2047u;
    return (q&sign)|(lo ? lo+offset : 0u)|((hi ? hi+offset : 0u)<<16);
}
__device__ __forceinline__ unsigned raw(unsigned q,unsigned tail) {
    return (q&(sign|field))|((tail&15u)<<11)|((tail&240u)<<23);
}

}
// An input row holds 4*5120 BF16 values. Use 640 independently scaled
// groups of 32. A row occupies exactly its original 40960-byte slot.
// Up to 600 groups per row have a fixed 16-byte exception area. The
// remaining 40 groups are selected from a run that needs no exceptions.
namespace residual393 {
using namespace span384;
constexpr int LANES=640;
constexpr int WORDS=10240;
constexpr int BASE=LANES*12;
constexpr int META=LANES/4;
constexpr int LENGTH=BASE+META;
constexpr int TRAIL=(LANES-40)*4;
static_assert(LENGTH+TRAIL==WORDS);

__device__ __forceinline__ uint4* hole(unsigned* base,unsigned* tails,int t) {
    if(t<40) return reinterpret_cast<uint4*>(base)+t;
    return reinterpret_cast<uint4*>(tails)+(t-40);
}

__global__ void encode_rows(const unsigned* src, unsigned* packet,unsigned char* selector,int rows) {
    int row=blockIdx.x, t=threadIdx.x;
    __shared__ unsigned used;
    if(!t)used=0;
    unsigned input[16];
    unsigned largest=0;
    #pragma unroll
    for(int j=0;j<16;j++) {
        input[j]=src[row*WORDS+j*LANES+t];
        largest=max(largest,peak(input[j]));
    }
    unsigned exponent=unsigned(max(0,int(largest>>7)-15));
    unsigned offset=exponent<<7;
    bool failed=false;
    #pragma unroll
    for(int j=0;j<16;j++) failed|=escapes(input[j],offset);
    __syncthreads();
    if(failed)atomicOr(&used,1u<<(t/40));
    __syncthreads();
    unsigned carrier=__ffs((~used)&0xffffu)-1;
    unsigned* out=packet+row*LENGTH;
    unsigned* headers=out+BASE;
    unsigned* side=packet+rows*LENGTH+row*TRAIL;
    if(!t) selector[row]=carrier<16 ? carrier : 255;
    if(carrier>=16) {
        #pragma unroll
        for(int i=0;i<12;i++) out[i*LANES+t]=input[i];
        *hole(headers,side,t)=make_uint4(input[12],input[13],input[14],input[15]);
        return;
    }
    reinterpret_cast<unsigned char*>(headers)[t]=failed?255:exponent;
    if(failed) offset=0;
    unsigned high[4];
    #pragma unroll
    for(int j=0;j<4;j++) {
        unsigned a=input[4*j],b=input[4*j+1],c=input[4*j+2],d=input[4*j+3];
        unsigned p=(a&sign)|(delta(a,offset)&field);
        unsigned q=(b&sign)|(delta(b,offset)&field);
        unsigned r=(c&sign)|(delta(c,offset)&field);
        unsigned s=((d&sign)>>4)|(delta(d,offset)&field);
        out[(3*j+0)*LANES+t]=p|((s<<11)&0x78007800u);
        out[(3*j+1)*LANES+t]=q|((s<<7)&0x78007800u);
        out[(3*j+2)*LANES+t]=r|((s<<3)&0x78007800u);
        high[j]=trailer(a)|(trailer(b)<<8)|(trailer(c)<<16)|(trailer(d)<<24);
    }
    if(t/40!=int(carrier)) {
        int j=(t<int(carrier*40))?t:t-40;
        reinterpret_cast<uint4*>(side)[j]=failed?make_uint4(high[0],high[1],high[2],high[3]):make_uint4(0,0,0,0);
    }
}

__global__ void decode_rows(const unsigned* packet,const unsigned* extension,
                            const unsigned char* selector,unsigned* dst,int rows) {
    int row=blockIdx.x, t=threadIdx.x;
    auto* out=dst+row*WORDS;
    const unsigned* src=packet+row*LENGTH;
    const unsigned* meta=src+BASE;
    auto* side=reinterpret_cast<const uint4*>(extension+row*TRAIL);
    int carrier=int(selector[row]);
    if(carrier>=16) {
        uint4 end=t<40?reinterpret_cast<const uint4*>(meta)[t]:side[t-40];
        #pragma unroll
        for(int j=0;j<12;j++) out[j*LANES+t]=src[j*LANES+t];
        out[12*LANES+t]=end.x;
        out[13*LANES+t]=end.y;
        out[14*LANES+t]=end.z;
        out[15*LANES+t]=end.w;
        return;
    }
    unsigned code=reinterpret_cast<const unsigned char*>(meta)[t];
    uint4 other={};
    if(code==255) {
        int i=t<carrier*40?t:t-40;
        if(t/40==carrier || i<0 || i>=600) asm volatile("trap;");
        other=side[i];
    }
    #pragma unroll
    for(int j=0;j<4;j++) {
        unsigned a=src[(j*3)*LANES+t],b=src[(j*3+1)*LANES+t],c=src[(j*3+2)*LANES+t];
        unsigned d=((a>>11)&0x000f000fu)|((b>>7)&0x00f000f0u)|
                   ((c>>3)&0x07000700u)|((c<<1)&sign);
        unsigned last=reinterpret_cast<unsigned*>(&other)[j];
        unsigned exp=code<<7;
        out[(j*4)*LANES+t]=(code==255?raw(a,last):restore(a,exp));
        out[(j*4+1)*LANES+t]=(code==255?raw(b,last>>8):restore(b,exp));
        out[(j*4+2)*LANES+t]=(code==255?raw(c,last>>16):restore(c,exp));
        out[(j*4+3)*LANES+t]=(code==255?raw(d,last>>24):restore(d,exp));
    }
}
}

extern "C" int encode393(const unsigned* src,unsigned* packet,unsigned char* flag,int rows,cudaStream_t stream) {
    if(!src||!packet||!flag||rows<1||rows>818||(uintptr_t(packet)&15))return -1;
    residual393::encode_rows<<<rows,640,0,stream>>>(src,packet,flag,rows);
    return int(cudaPeekAtLastError());
}

extern "C" int decode393(const unsigned* packet,const unsigned* extension,const unsigned char* flag,
                          unsigned* output,int rows,cudaStream_t stream) {
    if(!packet||!extension||!flag||!output||rows<1||rows>818||
            ((uintptr_t(packet)|uintptr_t(extension))&15))return -1;
    residual393::decode_rows<<<rows,640,0,stream>>>(packet,extension,flag,output,rows);
    return int(cudaPeekAtLastError());
}

extern "C" int mapped393(void* p, void** gpu) {
    if(!p||!gpu)return -1;
    cudaPointerAttributes attr{};
    auto result=cudaPointerGetAttributes(&attr,p);
    if(result!=cudaSuccess)return int(result);
    if(attr.type!=cudaMemoryTypeHost || !attr.devicePointer)return -2;
    *gpu=attr.devicePointer;
    return 0;
}
