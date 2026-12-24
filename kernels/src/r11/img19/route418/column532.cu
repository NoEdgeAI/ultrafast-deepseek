// One isolated CTA per 128-column output tile. Reconstruct the exact
// Stream-K boundaries and final FP32 order. The existing epoch and
// per-column reduction implementation is used without modification.
#include <stdint.h>
#include "../experts22/finishmoe22.cuh"
#include "../route80/direct105.cu"
namespace down532 {
using namespace exact105;
template<int B>__device__ __forceinline__ U rot(U v){
    return __funnelshift_l(v,v,B);
}
template<int M>__device__ __forceinline__ uint4 expand254(U w,U a,U b){
    constexpr U bits=0x81c081c0u;
    if constexpr((M&3)==0){
        auto one=[](U v){return ((v&0x70007000u)>>6)|(v&0x80008000u);};
        return make_uint4(mul(one(w<<12),a),mul(one(w<<4),b),
                          mul(one(w<<8),a),mul(one(w),b));
    }else if constexpr((M&3)==1){
        U next=rot<26>(w);
        U bot=(next&0xdc01dc01u)|(w&0x00880088u);
        U top=(next&0x01dc01dcu)|(w&0x88008800u);
        return make_uint4(mul(rot<12>(bot)&bits,a),mul((top<<4)&bits,b),
                          mul(rot<8>(bot)&bits,a),mul(top&bits,b));
    }else if constexpr((M&3)==2){
        // Unpack two nibbles into two adjacent exponent-byte groups.
        U lo=((w<<6)&0x1dc01dc0u)|(rot<12>(w)&0x80088008u);
        U hi=((w>>2)&0x1dc01dc0u)|(rot<4>(w)&0x80088008u);
        return make_uint4(mul(lo&bits,a),mul(hi&bits,b),
                          mul(rot<28>(lo)&bits,a),mul(rot<28>(hi)&bits,b));
    }else{
        U s=0x80008000u,v=0x01c001c0u;
        return make_uint4(mul(((w<<12)&s)|((w<<6)&v),a),mul(((w<<4)&s)|((w>>2)&v),b),
                          mul(((w<<8)&s)|((w<<2)&v),a),mul((w&s)|((w>>6)&v),b));
    }
}

template<int Variant>
__device__ __forceinline__ uint2 scales532(U bits,int shift){
    // Code c in 1..15. In each BF16 half the two powers of two collapse
    // to exponent 238+c. The scale planes retain their original bits.
    if constexpr(Variant==0){
        U v=(bits>>shift)&0x000f000fu;
        U pair=0x77007700u+(v<<7);
        return make_uint2(__byte_perm(pair,0,0x1010),__byte_perm(pair,0,0x3232));
    }else if constexpr(Variant==1){
        U bot=(bits>>shift)&15u,top=(bits>>(shift+16))&15u;
        return make_uint2((238u+bot)*0x00800080u,(238u+top)*0x00800080u);
    }else{
        U bot=(bits>>shift)&15u,top=(bits>>(shift+16))&15u;
        return make_uint2(0x77007700u+bot*0x00800080u,0x77007700u+top*0x00800080u);
    }
}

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
        uint2 word=scales532<Typ/4>(e,shift);
        U lo=word.x,hi=word.y;
        acc[j]=mma(expand254<Typ>(reinterpret_cast<U*>(&d0)[j],lo,hi),a,acc[j]);
        acc[j]=mma(expand254<Typ>(reinterpret_cast<U*>(&d1)[j],lo,hi),b,acc[j]);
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
extern "C" int column532(const unsigned*x,const uint4*w,const unsigned*s,__nv_bfloat16*y,
 const int*order,const int*expert,const int*length,int m,int choice,int unroll,int fixed,int grouping,
 cudaStream_t st,const end22::Params*msg){
 if(!x||!w||!s||!y||!order||!expert||!length||m<4||m>8||uintptr_t(x)%4||uintptr_t(w)%16||uintptr_t(s)%4||uintptr_t(y)%8)return -1;
 if(choice<0||choice>=12||unroll!=2||fixed!=1||uintptr_t(s)%4||
       (uintptr_t(order)|uintptr_t(expert)|uintptr_t(length))%4)return -5;
 if(grouping!=1&&grouping!=2&&grouping!=4&&grouping!=8&&grouping!=40)return -2;
 end22::Params packet={};
 if(msg){
   packet=*msg;
   if(packet.mode<0||packet.mode>3||!packet.error)return -3;
   if(packet.mode&&(!packet.side||!packet.local||!packet.arrivals||!packet.epochs))return -4;
   if(packet.mode>1&&(!packet.data||!packet.spill))return -5;
 }
 switch(choice){
    case 0:down532::project<2,2,0,1><<<m*240,128,0,st>>>(x,w,s,y,order,expert,length,m,packet,grouping);break;
    case 1:down532::project<2,2,1,1><<<m*240,128,0,st>>>(x,w,s,y,order,expert,length,m,packet,grouping);break;
    case 2:down532::project<2,2,2,1><<<m*240,128,0,st>>>(x,w,s,y,order,expert,length,m,packet,grouping);break;
    case 3:down532::project<2,2,3,1><<<m*240,128,0,st>>>(x,w,s,y,order,expert,length,m,packet,grouping);break;
    case 4:down532::project<2,2,4,1><<<m*240,128,0,st>>>(x,w,s,y,order,expert,length,m,packet,grouping);break;
    case 5:down532::project<2,2,5,1><<<m*240,128,0,st>>>(x,w,s,y,order,expert,length,m,packet,grouping);break;
    case 6:down532::project<2,2,6,1><<<m*240,128,0,st>>>(x,w,s,y,order,expert,length,m,packet,grouping);break;
    case 7:down532::project<2,2,7,1><<<m*240,128,0,st>>>(x,w,s,y,order,expert,length,m,packet,grouping);break;
    case 8:down532::project<2,2,8,1><<<m*240,128,0,st>>>(x,w,s,y,order,expert,length,m,packet,grouping);break;
    case 9:down532::project<2,2,9,1><<<m*240,128,0,st>>>(x,w,s,y,order,expert,length,m,packet,grouping);break;
    case 10:down532::project<2,2,10,1><<<m*240,128,0,st>>>(x,w,s,y,order,expert,length,m,packet,grouping);break;
    case 11:down532::project<2,2,11,1><<<m*240,128,0,st>>>(x,w,s,y,order,expert,length,m,packet,grouping);break;
    default:return -19;
 }
 return int(cudaPeekAtLastError());
}
namespace down532 {
__global__ void compare532(unsigned*errors){
    unsigned k=blockIdx.x*blockDim.x+threadIdx.x;
    const U v=(k&65535u)|(((k*317u+91345u)&65535u)<<16);
    unsigned a=1u+(k>>16), b=1+((k*7+(k>>16))%15u);
    unsigned sh=((k&1)*8+((k>>1)&1)*4);
    auto expected=decode<1>(v,scale(a),scale(b));
    U bits=(a|(b<<16))<<sh;
    #define CMP532(J) {auto words=scales532<J/4>(bits,sh); \
       auto y=expand254<J>(v,words.x,words.y); \
       if(y.x!=expected.x||y.y!=expected.y||y.z!=expected.z||y.w!=expected.w)atomicAdd(errors+J,1u);}
    CMP532(0) CMP532(1) CMP532(2) CMP532(3)
    CMP532(4) CMP532(5) CMP532(6) CMP532(7)
    CMP532(8) CMP532(9) CMP532(10) CMP532(11)
}
__global__ void nonzero532(const uint4*codes,int n,unsigned*errors){
    const int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=n*1600)return;
    if(t%1600>=1440)return;
    uint4 x=codes[t];
    #pragma unroll
    for(int j=0;j<4;j++){
        unsigned val=reinterpret_cast<unsigned*>(&x)[j];
        unsigned nz=val|(val>>1)|(val>>2)|(val>>3);
        if((nz&0x11111111u)!=0x11111111u){atomicExch(errors,1u);return;}
    }
}
}
extern "C" int test532(unsigned*errors,cudaStream_t stream){
    if(!errors||uintptr_t(errors)%4)return -41;
    down532::compare532<<<3840,256,0,stream>>>(errors);
    return int(cudaPeekAtLastError());
}
extern "C" int validate532(const uint4*s,unsigned*errors,int n,cudaStream_t st){
    if(!s||!errors||n!=384||uintptr_t(s)%16||uintptr_t(errors)%4)return -42;
    down532::nonzero532<<<(1600*n)/256,256,0,st>>>(s,n,errors);
    return int(cudaPeekAtLastError());
}
