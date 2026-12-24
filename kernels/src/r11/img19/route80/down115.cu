// One isolated CTA per 128-column output tile. Reconstruct the exact
// Stream-K boundaries and final FP32 order. The existing epoch and
// per-column reduction implementation is used without modification.
#include <stdint.h>
#include "../experts22/finishmoe22.cuh"
#include "direct105.cu"
namespace column115 {
using namespace exact105;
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
        U lo=scale((e>>shift)&15u),hi=scale((e>>(shift+16))&15u);
        acc[j]=mma(decode<Typ>(reinterpret_cast<U*>(&d0)[j],lo,hi),a,acc[j]);
        acc[j]=mma(decode<Typ>(reinterpret_cast<U*>(&d1)[j],lo,hi),b,acc[j]);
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
       end22::Params packet,int grouping){
    int n=*length/8;
    if(n<6||n>6*m||blockIdx.x>=unsigned(40*n))return;
    int stripe=int(blockIdx.x)/grouping,slot=stripe%n,col=(stripe/n)*grouping+int(blockIdx.x)%grouping;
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
    if(packet.mode)end22::finalize(packet,reinterpret_cast<const end22::U*>(out),m,n,col);
}
}
extern "C" int down115(const unsigned*x,const uint4*w,const unsigned*s,__nv_bfloat16*y,
 const int*order,const int*expert,const int*length,int m,int width,int unroll,int fixed,int grouping,
 cudaStream_t st,const end22::Params*msg){
 if(!x||!w||!s||!y||!order||!expert||!length||m<4||m>8||uintptr_t(x)%4||uintptr_t(w)%16||uintptr_t(s)%4||uintptr_t(y)%8)return -1;
 if(grouping!=1&&grouping!=2&&grouping!=4&&grouping!=8&&grouping!=40)return -2;
 end22::Params packet={};
 if(msg){
   packet=*msg;
   if(packet.mode<0||packet.mode>3||!packet.error)return -3;
   if(packet.mode&&(!packet.side||!packet.local||!packet.arrivals||!packet.epochs))return -4;
   if(packet.mode>1&&(!packet.data||!packet.spill))return -5;
 }
 #define DISPATCH(W,U,F) if(width==W&&unroll==U&&fixed==F){ \
    column115::project<W,U,1,F><<<m*240,W*64,0,st>>>(x,w,s,y,order,expert,length,m,packet,grouping);return cudaPeekAtLastError();}
 DISPATCH(1,1,0) DISPATCH(1,2,0) DISPATCH(1,3,0) DISPATCH(1,5,0)
 DISPATCH(2,1,0) DISPATCH(2,2,0) DISPATCH(2,3,0) DISPATCH(2,5,0)
 DISPATCH(1,1,1) DISPATCH(1,2,1) DISPATCH(2,1,1) DISPATCH(2,2,1)
 #undef DISPATCH
 return -6;
}
