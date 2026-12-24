// Proposed changes are strictly address hints. No activation output,
// sort, global writes, system fences, communication or mutable tensor.
#include <cuda_runtime.h>
#include <stdint.h>
#include "read450.h"
namespace opt450 {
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
template<int Late>
__device__ __forceinline__ U original(const C*up,const C*dn,const C*su,const C*sd,const int*order){
    // Match live235b: full W1, useful W2, interleaved per expert, scales last.
    int pos=(blockIdx.x*blockDim.x+threadIdx.x)*16;
    const int step=gridDim.x*blockDim.x*16;
    U v=0;
    #pragma unroll 1
    for(int j=Late?9:5;j<(Late?12:9);j++){
        unsigned e=order[j];
        if(e>=384u)continue;
        const C*x=up+e*1638400u;
        #pragma unroll 1
        while(pos<1638400){v^=load4(x+pos);pos+=step;}
        pos-=1638400;
        const C*y=dn+e*819200u;
        #pragma unroll 1
        while(pos<737280){v^=load4(y+pos);pos+=step;}
        pos-=737280;
    }
    constexpr int span=Late?51200:25600;
    #pragma unroll 1
    while(pos<12*span){
        int index=pos/span,offset=pos-index*span;
        unsigned e=order[index];
        if(e<384u)v^=load4((Late?su:sd)+e*span+offset);
        pos+=step;
    }
    return v;
}
template<int Late>
__global__ __launch_bounds__(256,1) void prefetch(const C*up,const C*dn,const C*su,const C*sd,
         const int*order,const int*enabled,const int*profile){
    if(!(*enabled&1))return;
    int id=*profile;
    Plan cfg=plan(id);
    U v=0;
    if(unsigned(id)-1u>=36u)v=original<Late>(up,dn,su,sd,order);
    else switch(cfg.method){
        case 1:v=lanes<1,Late>(cfg,up,dn,su,sd,order);break;
        case 2:v=lanes<2,Late>(cfg,up,dn,su,sd,order);break;
        case 3:v=lanes<3,Late>(cfg,up,dn,su,sd,order);break;
        default:v=lanes<0,Late>(cfg,up,dn,su,sd,order);break;
    }
    __shared__ volatile U keep[256];keep[threadIdx.x]=v;
}
}
using Byte450=unsigned char;
extern "C" int serve450(const Byte450*up,const Byte450*dn,const Byte450*su,const Byte450*sd,
         const int*order,const int*enabled,const int*profile,int part,int width,int blocks,cudaStream_t stream){
    if(!up||!dn||!su||!sd||!order||!enabled||!profile||width!=4||blocks!=48||unsigned(part)>1||
       ((uintptr_t(up)|uintptr_t(dn)|uintptr_t(su)|uintptr_t(sd))&127)||
       ((uintptr_t(order)|uintptr_t(enabled)|uintptr_t(profile))&3))return -7;
    if(part)opt450::prefetch<1><<<48,256,0,stream>>>(up,dn,su,sd,order,enabled,profile);
    else opt450::prefetch<0><<<48,256,0,stream>>>(up,dn,su,sd,order,enabled,profile);
    return int(cudaPeekAtLastError());
}
