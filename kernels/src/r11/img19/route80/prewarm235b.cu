// Isolated prefetch variants only. Every data access is read-only and
// bounded by the original expert shapes. No routing or arithmetic input
// can be produced by this entry point.
#include <cuda_runtime.h>
#include <stdint.h>
namespace warm235 {
using C=unsigned char;
using U=unsigned;
__device__ __forceinline__ U hint(const C *x){
    U a,b,c,d;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(a),"=r"(b),"=r"(c),"=r"(d):"l"(x):"memory");
    return a^b^c^d;
}
template<int Mode>
__device__ __forceinline__ void scales(const C*su,const C*sd,const int*order,
                    int first,int last,int& pos,int step,U&v){
    // Per-expert nibble-packed E8M0 arrays contain 51200 and 25600 bytes.
    constexpr int span=Mode==1?51200:Mode==2?25600:76800;
    #pragma unroll 1
    while(pos<(last-first)*span){
        int n=pos/span,off=pos-n*span;
        unsigned e=order[first+n];
        if(e<384u){
            if constexpr(Mode==1)v^=hint(su+e*51200u+off);
            else if constexpr(Mode==2)v^=hint(sd+e*25600u+off);
            else if(off<51200)v^=hint(su+e*51200u+off);
            else v^=hint(sd+e*25600u+(off-51200));
        }
        pos+=step;
    }
    pos-=(last-first)*span;
}
template<int Layout,int Mode,bool First>
__global__ void prewarm(const C*up,const C*dn,const C*su,const C*sd,const int*order,
       const int*enabled,int start,int n,int withdn,int a,int b){
    if(!(*enabled&1))return;
    int t=threadIdx.x;
    int pos=(blockIdx.x*blockDim.x+t)*16;
    int step=gridDim.x*blockDim.x*16;
    U v=0;
    if constexpr(First&&Mode!=0)scales<Mode>(su,sd,order,a,b,pos,step,v);
    constexpr int length=Layout==4?1638400:1474560;
    #pragma unroll 1
    for(int j=0;j<n;j++){
        int p=(Layout&2)?n-1-j:j;
        unsigned e=order[start+p];
        if(e>=384u)continue;
        const C*x=up+e*1638400u;
        #pragma unroll 1
        while(pos<length){
            unsigned i=pos;
            if constexpr(Layout!=4)i+=i/4608u*512u;
            v^=hint(x+i);
            pos+=step;
        }
        pos-=length;
        if(!(Layout&1)&&withdn){
            const C*y=dn+e*819200u;
            #pragma unroll 1
            while(pos<737280){v^=hint(y+pos);pos+=step;}
            pos-=737280;
        }
    }
    if((Layout&1)&&withdn){
        #pragma unroll 1
        for(int j=0;j<n;j++){
            unsigned e=order[start+j];if(e>=384u)continue;
            const C*y=dn+e*819200u;
            #pragma unroll 1
            while(pos<737280){v^=hint(y+pos);pos+=step;}
            pos-=737280;
        }
    }
    if constexpr(!First&&Mode!=0)scales<Mode>(su,sd,order,a,b,pos,step,v);
    __shared__ volatile U keep[256];keep[t]=v;
}
}
using C235=unsigned char;
extern "C" int read235(const C235*up,const C235*dn,const C235*su,const C235*sd,const int*order,const int*flag,
         int start,int n,int style,int blocks,int layout,int kind,int a,int b,cudaStream_t stream){
    if(!up||!dn||!su||!sd||!order||!flag||start<5||n<1||start+n>16||unsigned(style)>1u||blocks<16||blocks>128||
       a<0||a>=b||b>16||((uintptr_t(su)|uintptr_t(sd)|uintptr_t(up)|uintptr_t(dn))&127u)||
       ((uintptr_t(order)|uintptr_t(flag))&3u))return -1;
    #define FIRE(L,M,F) warm235::prewarm<L,M,F><<<blocks,256,0,stream>>>(up,dn,su,sd,order,flag,start,n,style,a,b)
    #define TRY(L) case L:switch(kind){case 0:FIRE(L,0,false);break;case 1:FIRE(L,1,false);break;case 2:FIRE(L,2,false);break;case 3:FIRE(L,3,false);break;case 4:FIRE(L,3,true);break;default:return -3;}break
    switch(layout){TRY(0);TRY(1);TRY(3);TRY(4);default:return -2;}
    #undef TRY
    #undef FIRE
    return int(cudaPeekAtLastError());
}
