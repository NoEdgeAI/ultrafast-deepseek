// Exact BF16 transport for TP8. Coalesce 32 lanes x 8 BF16 per packet.
// A common biased exponent bound makes the 4 most significant exponent bits
// recoverable from four low bits whenever the exponent range is <= 15.
// Exceptional packets (including NaN and infinity) carry all original bits.
// Store sign, mantissa and low exponent bits in 3 planes; a fourth plane
// exists only for the exceptional packets. This never rounds a token.
#include "striped.cu"
namespace lossless {
using uint=unsigned int;
using byte=unsigned char;
static constexpr int MAX_PACKETS=WIDTH/512;
static_assert(sizeof(((Region*)0)->exit)>=2*MAX_PACKETS*NR,"need metadata room");
__device__ __forceinline__ byte* head(Region* s,int rank){
    return (byte*)s->exit+MAX_PACKETS*rank;
}
__device__ __forceinline__ uint upper(Vec v){
    uint a=__byte_perm(v.x,v.y,0x7531);
    uint b=__byte_perm(v.z,v.w,0x7531);
    return ((a&0x78787878u)>>3)|((b&0x78787878u)<<1);
}
__device__ __forceinline__ void small(Vec v,uint2& l,uint& c){
    l.x=__byte_perm(v.x,v.y,0x6420);l.y=__byte_perm(v.z,v.w,0x6420);
    uint a=__byte_perm(v.x,v.y,0x7531);
    uint b=__byte_perm(v.z,v.w,0x7531);
    c=(a&0x07070707u)|((a&0x80808080u)>>4)|((b&0x07070707u)<<4)|(b&0x80808080u);
}
template<bool Full>
__device__ __forceinline__ uint back(uint s,uint u,uint cut){
    uint sign=(s&0x08000800u)<<4;
    uint low=s&0x07ff07ffu;
    if constexpr(Full)return low|sign|((u&0x000f000fu)<<11);
    return low|sign|((cut-low)&0x78007800u);
}
template<bool Full>
__device__ __forceinline__ Vec expand(uint2 l,uint c,uint u,uint e){
    uint cut=(127u+(e<<7))*0x00010001u;
    Vec r;
    r.x=back<Full>(__byte_perm(l.x,c,0x5140),__byte_perm(u,0,0x4140),cut);
    r.y=back<Full>(__byte_perm(l.x,c,0x7362),__byte_perm(u,0,0x4342),cut);
    r.z=back<Full>(__byte_perm(l.y,c>>4,0x5140),__byte_perm(u>>4,0,0x4140),cut);
    r.w=back<Full>(__byte_perm(l.y,c>>4,0x7362),__byte_perm(u>>4,0,0x4342),cut);
    return r;
}
__device__ __forceinline__ uint envelope(Vec v){
    uint a=(v.x>>7)&0xff00ffu,b=(v.y>>7)&0xff00ffu;
    uint c=(v.z>>7)&0xff00ffu,d=(v.w>>7)&0xff00ffu;
    uint lo=__vminu2(__vminu2(a,b),__vminu2(c,d));
    uint hi=__vmaxu2(__vmaxu2(a,b),__vmaxu2(c,d));
    lo=__reduce_min_sync(~0u,min(lo&255u,lo>>16));
    hi=__reduce_max_sync(~0u,max(hi&255u,hi>>16));
    return (hi-lo>15)?255:hi;
}
__device__ __forceinline__ void store(uint* p,byte* headers,int j,Vec v,int method){
    int lane=int(threadIdx.x)%32;
    uint e=envelope(v);
    if(method==1&&e==255){
        reinterpret_cast<Vec*>(p)[lane]=v;
    }else{
        uint2 l;uint s;small(v,l,s);
        reinterpret_cast<uint2*>(p)[lane]=l;
        p[64+lane]=s;
        if(e==255)p[96+lane]=upper(v);
    }
    if(lane==0)headers[j]=byte(e);
}
__device__ __forceinline__ Vec recover(const uint *p,uint2 l,uint c,uint e){
    if(e==255)return expand<true>(l,c,p[96+threadIdx.x%32],e);
    return expand<false>(l,c,0,e);
}
__device__ __forceinline__ Vec read(const uint* p,const byte* h,int j,int mode){
    int lane=int(threadIdx.x)%32;
    uint e=h[j];
    if(mode==1&&e==255)return reinterpret_cast<const Vec*>(p)[lane];
    uint2 l=reinterpret_cast<const uint2*>(p)[lane];
    return recover(p,l,p[64+lane],e);
}
__global__ void test(const Vec* x,Vec* y,uint* packed,byte* h,int n,int style){
    int t=threadIdx.x+blockDim.x*blockIdx.x;
    int j=t>>5;
    if(j>=n)return;
    uint* p=packed+128*j;
    store(p,h,j,x[t],style);
    __syncwarp();
    y[t]=read(p,h,j,style);
}
__global__ void publish(const Vec* x,Region* m,int r,int lo,int hi,int groups,int style){
    int lane=threadIdx.x%32;
    for(int u=(threadIdx.x+blockIdx.x*blockDim.x)/32;u<groups-(hi-lo);u+=blockDim.x*gridDim.x/32){
        int j=u<lo?u:u+(hi-lo);
        auto v=x[32*j+lane];
        store((uint*)m->inputs[r]+j*128,head(m,r),j,v,style);
    }
}
template<int N,int Mode>
__device__ __forceinline__ Vec collect(const Vec* x,Region* m,int r,int j){
    int lane=threadIdx.x%32;
    Vec v[N];
    if constexpr(Mode==1){
        #pragma unroll
        for(int k=0;k<N;k++)v[k]=k==r?x[32*j+lane]:read((uint*)m->inputs[k]+128*j,head(m,k),j,1);
    }else{
        uint2 data[N];
        uint meta[N],c[N];
        #pragma unroll
        for(int k=0;k<N;k++)if(k!=r){
            const uint* p=(const uint*)m->inputs[k]+128*j;
            data[k]=reinterpret_cast<const uint2*>(p)[lane];
            c[k]=p[64+lane];
            meta[k]=head(m,k)[j];
        }
        #pragma unroll
        for(int k=0;k<N;k++){
            if(k==r)v[k]=x[32*j+lane];
            else v[k]=recover((uint*)m->inputs[k]+128*j,data[k],c[k],meta[k]);
        }
    }
    Vec result;
    #pragma unroll
    for(int t=0;t<8;t++){
        float sum=0.f;
        #pragma unroll
        for(int k=0;k<N;k++)sum=__fadd_rn(sum,__bfloat162float(reinterpret_cast<__nv_bfloat16*>(v+k)[t]));
        reinterpret_cast<__nv_bfloat16*>(&result)[t]=__float2bfloat16_rn(sum);
    }
    return result;
}
template<int N, int Style,bool PackOut>
__global__ void compute(const Vec* x,Vec* y,Region* m,int r,int lo,int hi){
    int lane=threadIdx.x%32;
    for(int j=lo+(blockIdx.x*blockDim.x+threadIdx.x)/32;j<hi;j+=gridDim.x*(blockDim.x/32)){
        Vec v=collect<N,Style>(x,m,r,j);
        y[32*j+lane]=v;
        if constexpr(PackOut)store((uint*)m->output+128*j,head(m,NR),j,v,Style);
        else ((Vec*)m->output)[32*j+lane]=v;
    }
}
template<int Mode>
__global__ void unpack(Region* m,Vec* y,int lo,int hi,int n){
    int lane=threadIdx.x%32;
    for(int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;i<n-(hi-lo);i+=gridDim.x*(blockDim.x/32)){
        int j=i<lo?i:i+hi-lo;
        y[j*32+lane]=read((uint*)m->output+128*j,head(m,NR),j,Mode);
    }
}


template<int N,bool Trace>
int go(const Vec*x,Vec*y,Region*s,unsigned* seq,int r,int bytes,cudaStream_t st,Plan p,U*time){
    int n=bytes/512;
    int eq=N==8?6+p.tuning*2:2;
    auto split=[&](int a){return n*(N==8?a+(a>0?p.tuning-1:0)+(a>6?p.tuning-1:0):a)/eq;};
    int lo=split(r),hi=split(r+1);
    int style=(p.algorithm-30)%2;
    bool pack=p.algorithm>=32;
    if constexpr(Trace)ar7::tag<<<1,1,0,st>>>(time);
    publish<<<p.send,128,0,st>>>(x,s,r,lo,hi,n,style);
    if constexpr(Trace)ar7::tag<<<1,1,0,st>>>(time+1);
    stripes::gate<false,Trace,N><<<1,32,0,st>>>(s,seq,r,bytes,time);
    #define C(K,X) compute<N,K,X><<<p.threads/128,128,0,st>>>(x,y,s,r,lo,hi);
    switch(p.algorithm){
        case 30:C(0,false);break;
        case 31:C(1,false);break;
        case 32:C(0,true);break;
        case 33:C(1,true);break;
        default:return -4;
    }
    #undef C
    if constexpr(Trace)ar7::tag<<<1,1,0,st>>>(time+3);
    stripes::gate<true,Trace,N><<<1,32,0,st>>>(s,seq,r,bytes,time);
    if(pack){
        if(style==1)unpack<1><<<p.recv,128,0,st>>>(s,y,lo,hi,n);
        else unpack<0><<<p.recv,128,0,st>>>(s,y,lo,hi,n);
    }else stripes::transfer<false,false><<<p.recv,128,0,st>>>((Vec*)s->output,y,lo*32,hi*32,n*32);
    if constexpr(Trace){
        ar7::tag<<<1,1,0,st>>>(time+5);
        ar7::tag<<<1,1,0,st>>>(time+6);
    }
    return int(cudaPeekAtLastError());
}
}
extern "C" int lossless_ar(const void*x,void*y,void*dev,void*host,void*q,int rank,int bytes,cudaStream_t st,Plan p,U*time){
    if(p.nr!=2&&p.nr!=8)return -1;
    if(bytes<=0||bytes%512||bytes>WIDTH||rank<0||rank>=p.nr||p.send<1||p.send>96||p.recv>96||p.recv<1||
       p.nw!=0||p.tuning<1||p.tuning>3||p.threads>8192||p.threads<128||p.algorithm<30||p.algorithm>33)return -3;
    #define L(N,T) lossless::go<N,T>((const Vec*)x,(Vec*)y,(Region*)dev,(unsigned*)q,rank,bytes,st,p,time)
    if(time)return p.nr==8?L(8,true):L(2,true);
    return p.nr==8?L(8,false):L(2,false);
    #undef L
}
extern "C" int test_coding(const void* x,void*y,void *packed,void* h,int groups,int style,cudaStream_t st){
    if(groups<1||groups>4194304||style<0||style>1)return -1;
    lossless::test<<<(groups+3)/4,128,0,st>>>((const Vec*)x,(Vec*)y,(uint*)packed,(unsigned char*)h,groups,style);
    return int(cudaPeekAtLastError());
}
