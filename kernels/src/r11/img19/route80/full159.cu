// One exact MP×16 tile for every original vocabulary row.
// Typical bytes have 0x38..0x3f without sign. Preserve the fourth
// exponent bit for atypical packets in a secondary byte stream.
#include "../../mat/engine.cuh"
#include <stdint.h>
namespace full159 {
using U=unsigned;
struct alignas(32) Packet12{uint2 low[32];U ctrl[32];};
static_assert(sizeof(Packet12)==384);
__device__ __forceinline__ uint4 load_weight(const U*w,int block,int lane){
    int t=block/320,k=block%320;
    const U*a=w+(t*16+lane/4)*2560+k*8+(lane&3);
    return make_uint4(a[0],a[20480],a[4],a[20484]);
}
__global__ void pack(const U*w,Packet12*q,U*header,unsigned char*extra,U*check,U maxside){
    const U packet=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x&31;
    uint4 src=load_weight(w,packet,lane);
    U b[4]={src.x,src.y,src.z,src.w};
    U ctrl=0,flags=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        U t=b[j];
        if((t&0x70007000u)!=0x30003000u)atomicAdd(check+1,1u);
        ctrl|=(((t>>8)&0x00070007u)|((t>>12)&0x00080008u))<<(4*j);
        flags|=((~t>>11)&1u)<<j;
        flags|=((~t>>27)&1u)<<(j+4);
    }
    q[packet].low[lane]=make_uint2((b[0]&0x00ff00ffu)|((b[1]&0x00ff00ffu)<<8),
                                    (b[2]&0x00ff00ffu)|((b[3]&0x00ff00ffu)<<8));
    q[packet].ctrl[lane]=ctrl;
    U idx=0;
    if(__any_sync(0xffffffffu,flags!=0)){
        if(!lane)idx=1u+atomicAdd(check,1u);
        idx=__shfl_sync(0xffffffffu,idx,0);
        if(idx>=maxside){if(!lane)atomicAdd(check+1,1u);idx=0;}
        else extra[idx*32+lane]=static_cast<unsigned char>(flags);
    }
    if(!lane)header[packet]=idx;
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
__global__ void verify(const U*w,const Packet12*q,const U*header,const unsigned char*extra,U*check){
    const U packet=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x&31;
    uint4 src=load_weight(w,packet,lane);
    uint4 got=decode<true>(q+packet,lane,header[packet],extra);
    uint4 other=decode<false>(q+packet,lane,header[packet],extra);
    if(src.x!=got.x||src.y!=got.y||src.z!=got.z||src.w!=got.w||
       src.x!=other.x||src.y!=other.y||src.z!=other.z||src.w!=other.w)atomicAdd(check+2,1u);
}
template<int R,int V>__global__ __launch_bounds__(32)
void full(const unsigned*__restrict__ x,const Packet12*__restrict__ q,const U*__restrict__ header,
      const unsigned char*__restrict__ extra,BF*__restrict__ out,int m,int n,int cols){
    int tile=blockIdx.x,l=threadIdx.x,g=l>>2,t=l&3;
    int row=t*2,col=tile*16+g;
    float4 acc={};
    if(tile<n/16){
        q+=tile*320;header+=tile*320;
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
}
extern "C" int pack159(const unsigned*w,full159::Packet12*pack,unsigned*header,unsigned char*extra,unsigned*err,
                   int valid,int capacity,cudaStream_t st){
    if(!w||!pack||!header||!extra||!err||valid<14592||valid>17952||valid%16||capacity<1||uintptr_t(pack)%128)return -1;
    // Each warp packs 256 weights. A zero descriptor means no exceptions.
    auto rc=cudaMemsetAsync(extra,0,32,st);if(rc!=cudaSuccess)return rc;
    full159::pack<<<valid*5,128,0,st>>>(w,pack,header,extra,err,capacity);
    if(cudaPeekAtLastError()!=cudaSuccess)return -2;
    full159::verify<<<valid*5,128,0,st>>>(w,pack,header,extra,err);
    return int(cudaPeekAtLastError());
}
extern "C" int full159run(const unsigned*x,const full159::Packet12*q,const unsigned*header,
          const unsigned char*extra,BF*y,int m,int valid,int cols,int unroll,int mode,cudaStream_t st){
    if(!x||!q||!header||!extra||!y||m<2||m>8||valid>cols||valid%16||valid<14592||
       (cols!=16160&&cols!=16384)||uintptr_t(q)%128)return -3;
    #define GO(N,M) if(unroll==N&&mode==M){full159::full<N,M><<<cols/16,32,0,st>>>(x,q,header,extra,y,m,valid,cols);return int(cudaPeekAtLastError());}
    #define RUN(N) GO(N,0) GO(N,1) GO(N,2) GO(N,3)
    RUN(4) RUN(8) RUN(16) RUN(32)
    return -4;
}
