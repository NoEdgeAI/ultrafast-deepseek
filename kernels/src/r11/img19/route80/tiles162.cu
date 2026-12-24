// One exact MP×16 tile for every original vocabulary row.
// Typical bytes have 0x38..0x3f without sign. Preserve the fourth
// exponent bit for atypical packets in a secondary byte stream.
#include "../../mat/engine.cuh"
#include <stdint.h>
namespace tiles162 {
using U=unsigned;
struct alignas(32) Packet12{uint2 low[32];U ctrl[32];};
static_assert(sizeof(Packet12)==384);
struct alignas(128) Tile{
    Packet12 packets[320];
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
    Packet12*q=tile.packets;U*header=tile.map;auto*extra=tile.extra;
    uint4 src=load_weight(w,packet,lane);
    U b[4]={src.x,src.y,src.z,src.w};
    U ctrl=0,flags=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        U t=b[j];
        if((t&0x70007000u)!=0x30003000u)atomicAdd(check,1u);
        ctrl|=(((t>>8)&0x00070007u)|((t>>12)&0x00080008u))<<(4*j);
        flags|=((~t>>11)&1u)<<j;
        flags|=((~t>>27)&1u)<<(j+4);
    }
    q[local].low[lane]=make_uint2((b[0]&0x00ff00ffu)|((b[1]&0x00ff00ffu)<<8),
                                    (b[2]&0x00ff00ffu)|((b[3]&0x00ff00ffu)<<8));
    q[local].ctrl[lane]=ctrl;
    U idx=0;
    if(__any_sync(0xffffffffu,flags!=0)){
        if(!lane)idx=1u+atomicAdd(&tile.counter,1u);
        idx=__shfl_sync(0xffffffffu,idx,0);
        if(idx>=279){if(!lane)atomicAdd(check,1u);idx=0;}
        else extra[idx*32+lane]=static_cast<unsigned char>(flags);
    }
    if(!lane)header[local]=idx;
}
template<bool late>
__device__ __forceinline__ uint4 decode(const Packet12*__restrict__ words,int lane,U idx,
              const unsigned char*__restrict__ extra){
    uint2 data=words->low[lane];U control=words->ctrl[lane];
    uint4 r;U* v=(U*)&r;
    #pragma unroll
    for(int j=0;j<4;j++){
        U low=((j<2?data.x:data.y)>>((j&1)*8))&0x00ff00ffu;
        U exponent=((control>>(4*j))&0x00070007u)<<8;
        U sign=(control<<(12-4*j))&0x80008000u;
        v[j]=low|exponent|0x38003800u|sign;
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
    uint4 got=decode<false>(tile.packets+local,lane,ix,tile.extra);
    if(src.x!=got.x||src.y!=got.y||src.z!=got.z||src.w!=got.w)atomicAdd(check+1,1u);
}
template<int R,int V>__global__ __launch_bounds__(32)
void full(const U*__restrict__ x,const Tile*__restrict__ tiles,BF*__restrict__ out,int m,int n,int cols){
    int tile=blockIdx.x,l=threadIdx.x,g=l>>2,t=l&3;
    int row=t*2,col=tile*16+g;
    float4 acc={};
    if(tile<n/16){
        const Packet12*q=tiles[tile].packets;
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
                    uint4 w=decode<(V&1)>(q+p,l,ix,extra);
                    acc=product(w,make_uint2(a[p*8],a[p*8+4]),acc);
                }
            }
        }else{
            #pragma unroll R
            for(int j=0;j<320;j++){
                uint4 w=decode<(V&1)>(q+j,l,header[j],extra);
                acc=product(w,make_uint2(a[j*8],a[j*8+4]),acc);
            }
        }
    }
    if(row<m){out[row*cols+col]=__float2bfloat16_rn(acc.x);out[row*cols+col+8]=__float2bfloat16_rn(acc.z);}
    if(row+1<m){out[(row+1)*cols+col]=__float2bfloat16_rn(acc.y);out[(row+1)*cols+col+8]=__float2bfloat16_rn(acc.w);}
}
__global__ void restore(const Tile* __restrict__ packed,unsigned*__restrict__ out,int n){
    int q=blockIdx.x*blockDim.x+threadIdx.x,packet=q>>5,lane=q&31;
    int k=packet%320,tile=packet/320,g=lane/4,t=lane&3;
    unsigned* row=out+(tile*16+g)*2560+k*8+t;
    uint4 v={};
    if(tile*16<n)v=decode<false>(packed[tile].packets+k,lane,packed[tile].map[k],packed[tile].extra);
    row[0]=v.x;row[20480]=v.y;row[4]=v.z;row[20484]=v.w;
}
}
using tiles162::Tile;
extern "C" int expand15(const Tile*packed,unsigned*out,int valid,int n,cudaStream_t st){
    if(!packed||!out||n%16||n>17952||n<16||valid<0||valid%16||valid>n||uintptr_t(packed)%128)return -76;
    tiles162::restore<<<n/16*80,128,0,st>>>(packed,out,valid);
    return int(cudaPeekAtLastError());
}
extern "C" int prepare_head(const unsigned*src,Tile*dst,unsigned*err,int n,int bytes,cudaStream_t st){
    if(!src||!dst||!err||bytes<(n/16)*(int)sizeof(Tile)||n>17952||n<16||n%16||uintptr_t(dst)%128)return -71;
    auto rc=cudaMemsetAsync(dst,0,(n/16)*sizeof(Tile),st);
    if(rc!=cudaSuccess)return int(rc);
    tiles162::pack<<<n*5,128,0,st>>>(src,dst,err);
    if(cudaPeekAtLastError()!=cudaSuccess)return -73;
    tiles162::verify<<<n*5,128,0,st>>>(src,dst,err);
    return int(cudaPeekAtLastError());
}
extern "C" int project15(const unsigned*x,const Tile*q,BF*y,int m,int valid,int cols,cudaStream_t st){
    if(!x||!q||!y||m<2||m>8||(cols!=16160&&cols!=16384)||valid%16||valid>cols||valid<14592||uintptr_t(q)%128)return -75;
    tiles162::full<32,2><<<cols/16,32,0,st>>>(x,q,y,m,valid,cols);
    return int(cudaPeekAtLastError());
}
