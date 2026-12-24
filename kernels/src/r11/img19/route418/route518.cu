// One exact MP×16 tile for every original vocabulary row.
// Typical bytes have 0x38..0x3f without sign. Preserve the fourth
// exponent bit for atypical packets in a secondary byte stream.
#include "../../mat/engine.cuh"
#include <stdint.h>
namespace dispatch518 {
using U=unsigned;
struct alignas(32) Packet12{uint2 low[32];U ctrl[32];};
static_assert(sizeof(Packet12)==384);
struct alignas(128) Tile{
    uint2 high[320*32];
    U low[320*32];
    U map[320];
    unsigned char extra[279*32];
    U counter;
    U pad[7];
};
static_assert(sizeof(Tile)==16*8320);
static_assert(sizeof(Tile)%128==0);
__device__ __forceinline__ uint4 load_weight(const U*w,int block,int lane){
    int t=block/320,k=block%320;
    const U*a=w+(t*16+lane/4)*2560+k*8+(lane&3);
    return make_uint4(a[0],a[20480],a[4],a[20484]);
}
__global__ void pack(const U*w,Tile*tiles,U*check){
    const U packet=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x&31;
    auto&tile=tiles[packet/320];
    unsigned local=packet%320;
    U*header=tile.map;auto*extra=tile.extra;
    uint4 src=load_weight(w,packet,lane);
    U b[4]={src.x,src.y,src.z,src.w};
    U ctrl=0,flags=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        U t=b[j];
        if((t&0x70007000u)!=0x30003000u)atomicAdd(check,1u);
        ctrl|=(t&0x000f000fu)<<(4*j);
        b[j]=((t>>4)&0x007f007fu)|((t>>8)&0x00800080u);
        flags|=((~t>>11)&1u)<<j;
        flags|=((~t>>27)&1u)<<(j+4);
    }
    tile.high[local*32+lane]=make_uint2((b[0]&0x00ff00ffu)|((b[1]&0x00ff00ffu)<<8),
                                    (b[2]&0x00ff00ffu)|((b[3]&0x00ff00ffu)<<8));
    tile.low[local*32+lane]=ctrl;
    U idx=0;
    if(__any_sync(0xffffffffu,flags!=0)){
        if(!lane)idx=1u+atomicAdd(&tile.counter,1u);
        idx=__shfl_sync(0xffffffffu,idx,0);
        if(idx>=279){if(!lane)atomicAdd(check,1u);idx=0;}
        else extra[idx*32+lane]=static_cast<unsigned char>(flags);
    }
    if(!lane)header[local]=idx;
}
template<bool late,int Mid>
__device__ __forceinline__ uint4 decode(const Tile*__restrict__ plane,int pos,U idx,
              const unsigned char*__restrict__ extra){
    int lane=pos&31;
    uint2 data=plane->high[pos];
    U control;
    if constexpr(Mid<0)control=plane->low[pos];
    uint4 r;U* v=(U*)&r;
    #pragma unroll
    for(int j=0;j<4;j++){
        U high=(j<2?data.x:data.y)>>((j&1)*8);
        U sign=(high<<8)&0x80008000u;
        U coarse=(high<<4)&0x07f007f0u;
        U exp=0x38003800u;
        U fine;
        if constexpr(Mid<0)fine=(control>>(4*j))&0x000f000fu;
        else fine=U(Mid)*0x00010001u;
        v[j]=sign|exp|coarse|fine;
    }
    if(!late||idx){
        U marks=U(extra[32*idx+lane])*0x1001u;
        #pragma unroll
        for(int j=0;j<4;j++)v[j]^=(marks<<(11-j))&0x08000800u;
    }
    return r;
}
__global__ void verify(const U*w,const Tile*tiles,U*check){
    const U packet=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x&31;
    uint4 src=load_weight(w,packet,lane);
    const auto&tile=tiles[packet/320];unsigned local=packet%320;
    U ix=tile.map[local];
    if(ix>=279){atomicAdd(check,1u);return;}
    uint4 got=decode<false,-1>(&tile,local*32+lane,ix,tile.extra);
    if(src.x!=got.x||src.y!=got.y||src.z!=got.z||src.w!=got.w)atomicAdd(check+1,1u);
}
template<int R,int V,int Mid>__device__ __forceinline__
void full(const U*__restrict__ x,const Tile*__restrict__ tiles,BF*__restrict__ out,int m,int n,int cols){
    int tile=blockIdx.x,l=threadIdx.x,g=l>>2,t=l&3;
    int row=t*2,col=tile*16+g;
    float4 acc={};
    if(tile<n/16){
        const Tile*q=tiles+tile;
        const U*header=tiles[tile].map;const unsigned char*extra=tiles[tile].extra;
        const U*a=x+(g<m?g:0)*2560+t;
        if constexpr(V&2){
            #pragma unroll 1
            for(int base=0;base<320;base+=32){
                U descriptor=header[base+l];
                #pragma unroll R
                for(int j=0;j<32;j++){
                    int p=base+j;
                    U ix=__shfl_sync(0xffffffffu,descriptor,j);
                    uint4 w=decode<(V&1),Mid>(q,p*32+l,ix,extra);
                    acc=product(w,make_uint2(a[p*8],a[p*8+4]),acc);
                }
            }
        }else{
            #pragma unroll R
            for(int j=0;j<320;j++){
                uint4 w=decode<(V&1),Mid>(q,j*32+l,header[j],extra);
                acc=product(w,make_uint2(a[j*8],a[j*8+4]),acc);
            }
        }
    }
    if(row<m){out[row*cols+col]=__float2bfloat16_rn(acc.x);out[row*cols+col+8]=__float2bfloat16_rn(acc.z);}
    if(row+1<m){out[(row+1)*cols+col]=__float2bfloat16_rn(acc.y);out[(row+1)*cols+col+8]=__float2bfloat16_rn(acc.w);}
}

__global__ __launch_bounds__(32) void choose(const U*__restrict__ x,const Tile*__restrict__ w,
                  BF*__restrict__ out,const U*__restrict__ mode,int valid){
    // The setting belongs to the request. Never update during a graph replay.
    U enabled=threadIdx.x==0?mode[0]:0;
    enabled=__shfl_sync(0xffffffffu,enabled,0);
    if(enabled==1u)full<16,2,8>(x,w,out,7,valid,16384);
    else full<32,2,-1>(x,w,out,7,valid,16384);
}
}
extern "C" int route518(const unsigned*x,const dispatch518::Tile*w,BF*out,const unsigned*gate,
                       int rows,int valid,int cols,cudaStream_t st){
    if(!x||!w||!out||!gate||rows!=7||(valid!=14592&&valid!=16384)||cols!=16384)return -151;
    if((uintptr_t(w)%128)||((uintptr_t(x)|uintptr_t(out))&15)||(uintptr_t(gate)%4))return -152;
    if(uintptr_t(x)==uintptr_t(out)||uintptr_t(w)==uintptr_t(out)||uintptr_t(out)==uintptr_t(gate))return -153;
    dispatch518::choose<<<1024,32,0,st>>>(x,w,out,gate,valid);
    return int(cudaPeekAtLastError());
}
