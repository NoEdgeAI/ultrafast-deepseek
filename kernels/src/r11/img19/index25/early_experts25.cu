// Read immutable predicted experts only. The expanded range is distinct
// from the first four/five already warmed in the attention collective.
// No actual routing result or activation is consumed or changed.
#include <cuda_runtime.h>
#include <stdint.h>
using C=uint8_t;
using U=uint32_t;
__device__ __forceinline__ U read_only25(const C*x){
    U a,b,c,d;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(a),"=r"(b),"=r"(c),"=r"(d):"l"(x):"memory");
    return a^b^c^d;
}
template<int Style> __global__ void feed25(const C*up,const C*dn,const int*order,const int*enabled,int expected,int start,int num){
    if(!(*enabled&expected))return;
    int t=threadIdx.x;
    int pos=(blockIdx.x*blockDim.x+t)*16;
    int step=gridDim.x*blockDim.x*16;
    constexpr int first=Style==2?819200:1638400;
    constexpr int last=Style==1?737280:0;
    U test=0;
    #pragma unroll 1
    for(int i=0;i<num;i++){
        const unsigned idx=order[start+i];
        if(idx>=384u)continue;
        const C*a=up+idx*1638400u;
        #pragma unroll 1
        while(pos<first){test^=read_only25(a+pos);pos+=step;}
        pos-=first;
        if constexpr(last>0){
            const C*b=dn+idx*819200u;
            #pragma unroll 1
            while(pos<last){test^=read_only25(b+pos);pos+=step;}
            pos-=last;
        }
    }
    __shared__ volatile U keep[256];
    keep[t]=test;
}
extern "C" int ahead25(const C*up,const C*dn,const int*order,const int*enabled,int bit,int start,int num,int style,int ncta,cudaStream_t st){
    if(!up||!dn||!order||!enabled||bit<1||bit>7||start<4||num<1||start+num>8||style<0||style>2||ncta<8||ncta>128||
        ((uintptr_t(up)|uintptr_t(dn))&127u)||((uintptr_t(order)|uintptr_t(enabled))&3))return -12;
    #define WARM25(S) feed25<S><<<ncta,256,0,st>>>(up,dn,order,enabled,bit,start,num)
    if(style==0){WARM25(0);}else if(style==1){WARM25(1);}else{WARM25(2);}
    #undef WARM25
    return cudaPeekAtLastError();
}
