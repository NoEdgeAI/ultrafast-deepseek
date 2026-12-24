// 1 warp. Each rank writes exactly one system-release, naturally aligned
// 64-bit packet. Other ranks only perform matching ordinary acquire loads.
// There are no read/modify/write operations across processors.
#include <cuda_runtime.h>
#include <stdint.h>
#include <math_constants.h>
using U=unsigned long long;
namespace pick {
__device__ __forceinline__ void post(U*cell,U v){
    asm volatile("st.release.sys.global.u64 [%0], %1;"::"l"(cell),"l"(v):"memory");
}
__device__ __forceinline__ U read(const U*cell){
    U value;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];":"=l"(value):"l"(cell):"memory");
    return value;
}
// Earlier block wins ties. The group or block index is not the token.
__device__ __forceinline__ void choose(float& score,int& order,int& id){
    const unsigned mask=0xffffffffu;
    #pragma unroll
    for(int d=16;d;d>>=1){
        float other=__shfl_xor_sync(mask,score,d);
        int q=__shfl_xor_sync(mask,order,d);
        int j=__shfl_xor_sync(mask,id,d);
        bool keep=score>other||(score==other&&order<q);
        if(!keep){score=other;order=q;id=j;}
    }
}
template<int N,int G>
__global__ void winner(const float* __restrict__ src,const int*slot,void*out,U*h,
                       unsigned*seq,int rank,int width,int delay){
    int tx=threadIdx.x;
    unsigned counter=*((volatile unsigned*)seq)+1;
    int parity=counter&1;
    unsigned epoch=counter&32767u;
    float score=src[tx];
    int word=int(src[32+tx]),index=tx;
    // Valid finite and -inf logits only. Never let a NaN win silently.
    if(__any_sync(0xffffffff,isnan(score)))asm volatile("trap;");
    choose(score,index,word);
    // Two banks are necessary. Before reusing k-2 every rank must have
    // posted k-1, so all k-2 readers have finished. Epoch wraps every 32768
    // requests to this kernel while each bank advances every two requests.
    U*bank=h+128*parity;
    U data=(U(epoch)<<49)|(U(word&131071)<<32)|__float_as_uint(score);
    __syncwarp();
    if(!tx){
        post(bank+rank*G,data);
        *seq=counter;
    }
    __syncwarp();
    U packet=0;
    if(tx<N){
        if(tx==rank)packet=data;
        else{
            auto start=clock64();
            for(;;){
                packet=read(bank+tx*G);
                if(unsigned(packet>>49)==epoch)break;
                if(clock64()-start>5000000000ULL)asm volatile("trap;");
                if(delay)__nanosleep(delay);
            }
        }
    }
    index=tx;
    score=tx<N?__uint_as_float(unsigned(packet)):-CUDART_INF_F;
    word=int((packet>>32)&131071);
    choose(score,index,word);
    if(!tx){
        int result=*slot>=0&&score>-CUDART_INF_F?word:0;
        if(width==4)*((int*)out)=result;
        else *((long long*)out)=result;
    }
}
}
extern "C" int ballot14(const float*src,const int*slot,void*out,U*h,unsigned*q,int rank,int nr,int gap,int width,int delay,cudaStream_t st){
    if(!src||!slot||!out||!h||!q||((uintptr_t)h%128)||(nr!=2&&nr!=8)||rank<0||rank>=nr||
       (width!=4&&width!=8)||delay<0||delay>512)return -31;
    #define C(G) case G:if(nr==8){pick::winner<8,G><<<1,32,0,st>>>(src,slot,out,h,q,rank,width,delay);}else{pick::winner<2,G><<<1,32,0,st>>>(src,slot,out,h,q,rank,width,delay);}break
    switch(gap){C(1);C(2);C(4);C(8);C(16);default:return -32;}
    #undef C
    return int(cudaPeekAtLastError());
}
