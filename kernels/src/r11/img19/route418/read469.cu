// Proposed changes are strictly address hints. No activation output,
// sort, global writes, system fences, communication or mutable tensor.
#include <cuda_runtime.h>
#include <stdint.h>
#include "read469.h"
namespace opt469 {
using C=unsigned char;
using U=unsigned;
__device__ __forceinline__ U load4(const C*p){
   U a,b,c,d;
   asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(a),"=r"(b),"=r"(c),"=r"(d):"l"(p):"memory");
   return a^b^c^d;
}
template<int Method>
__device__ __forceinline__ U hint(const C*p){
    if constexpr(Method==0)return load4(p);
    if constexpr(Method==1){
        U a;
        asm volatile("ld.global.cg.u32 %0,[%1];":"=r"(a):"l"(p):"memory");
        return a;
    }
    if constexpr(Method==2){
        asm volatile("prefetch.global.L2 [%0];"::"l"(p):"memory");
    }
    if constexpr(Method==3){
        asm volatile("prefetch.global.L2::evict_last [%0];"::"l"(p):"memory");
    }
    return 0;
}
template<int Method,int Group>
__device__ __forceinline__ void band(Plan cfg,int late,const C*table,const int*order,U&v,int&pos){
    const auto q=get(cfg,late,Group);
    constexpr int size=Method==0?16:32;
    int step=gridDim.x*blockDim.x*size;
    #pragma unroll 1
    for(int k=q.start;k<q.end;k++){
        const unsigned e=unsigned(order[k]);
        if(e<384u){
            const C*ptr=table+e*unsigned(q.stride);
            #pragma unroll 1
            while(pos<q.span){
                auto idx=position(cfg,Group,pos);
                v^=hint<Method>(ptr+idx);pos+=step;
            }
        }else if(pos<q.span){
            pos+=((q.span-pos+step-1)/step)*step;
        }
        pos-=q.span;
    }
}
template<int Method,int Late>
__device__ __forceinline__ U lanes(Plan cfg,const C*up,const C*dn,const C*su,const C*sd,const int*order){
    int pos=(blockIdx.x*blockDim.x+threadIdx.x)*(Method==0?16:32);
    const C*scales=Late==cfg.scale?sd:su;
    U v=0;
    if(cfg.front)band<Method,2>(cfg,Late,scales,order,v,pos);
    band<Method,0>(cfg,Late,up,order,v,pos);
    band<Method,1>(cfg,Late,dn,order,v,pos);
    if(!cfg.front)band<Method,2>(cfg,Late,scales,order,v,pos);
    return v;
}

// Zero selector reproduces the original address sequences: R164 for the
// first M5/M6, R85 for the first M8, R235b for their last reads.
template<int Late>
__device__ __forceinline__ U legacy(const C*up,const C*dn,const C*su,const C*sd,const int*order,int m){
    int pos=(blockIdx.x*blockDim.x+threadIdx.x)*16;
    int step=gridDim.x*blockDim.x*16;
    bool wide=m==8;
    int start=Late?(wide?13:11):5, count=Late?3:(wide?8:6);
    const int span=wide?1638400:1474560;
    U v=0;
    #pragma unroll 1
    for(int j=0;j<count;j++){
        unsigned e=order[start+(wide?j:count-1-j)];
        if(e>=384u)continue;
        #pragma unroll 1
        while(pos<span){
            int at=wide?pos:pos+(pos/4608)*512;
            v^=load4(up+e*1638400u+at);pos+=step;
        }
        pos-=span;
        if(Late&&wide){
            #pragma unroll 1
            while(pos<737280){v^=load4(dn+e*819200u+pos);pos+=step;}
            pos-=737280;
        }
    }
    if(!wide){
        #pragma unroll 1
        for(int j=0;j<count;j++){
            unsigned e=order[start+j];if(e>=384u)continue;
            #pragma unroll 1
            while(pos<737280){v^=load4(dn+e*819200u+pos);pos+=step;}
            pos-=737280;
        }
    }
    if constexpr(Late){
        const int total=wide?16:14;
        #pragma unroll 1
        while(pos<total*76800){
            unsigned e=order[pos/76800];int off=pos%76800;
            if(e<384u)v^=load4(off<51200?su+e*51200u+off:sd+e*25600u+(off-51200));
            pos+=step;
        }
    }
    return v;
}
template<int Late>
__global__ __launch_bounds__(256,1) void fetch469(const C*up,const C*dn,const C*su,const C*sd,
             const int*order,const int*enabled,const int*profile,int width){
    if(!(*enabled&1))return;
    int id=*profile;
    U v;
    if(unsigned(id)-1u>=36u)v=legacy<Late>(up,dn,su,sd,order,width);
    else{
        const auto p=plan(id);
        v=p.method==1?lanes<1,Late>(p,up,dn,su,sd,order):lanes<2,Late>(p,up,dn,su,sd,order);
    }
    __shared__ volatile U done[256];done[threadIdx.x]=v;
}
}
using Byte469=unsigned char;
extern "C" int serve469(const Byte469*up,const Byte469*dn,const Byte469*su,const Byte469*sd,
         const int*order,const int*enabled,const int*profile,int part,int width,int blocks,cudaStream_t stream){
    if(!up||!dn||!su||!sd||!order||!enabled||!profile||unsigned(part)>1||
        (width!=5&&width!=6&&width!=8)||blocks!=((width==8&&!part)?32:48)||
        ((uintptr_t(up)|uintptr_t(dn)|uintptr_t(su)|uintptr_t(sd))&127)||
        ((uintptr_t(order)|uintptr_t(enabled)|uintptr_t(profile))&3))return -7;
    if(part)opt469::fetch469<1><<<blocks,256,0,stream>>>(up,dn,su,sd,order,enabled,profile,width);
    else opt469::fetch469<0><<<blocks,256,0,stream>>>(up,dn,su,sd,order,enabled,profile,width);
    return int(cudaPeekAtLastError());
}
