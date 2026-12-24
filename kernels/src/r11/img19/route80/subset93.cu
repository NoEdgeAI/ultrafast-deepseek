// Read a static subset of the exact BF16 13-bit checkpoint view. Optional
// extra rows can come only from known prefix IDs. Never a target projector.
// Header and product definitions are the already qualified 1214 ones.
#include "../head_trial.cu"
namespace sample93 {
__global__ void blank(BF* __restrict__ y,const int* __restrict__ recent,
       const int* __restrict__ set,int* extras,int n){
    const int ix=blockIdx.x*256+threadIdx.x;
    constexpr int total=7*16384;
    if(ix<total/2)reinterpret_cast<unsigned*>(y)[ix]=0xc61cc61cu;
    if(blockIdx.x>=1||!recent||threadIdx.x>=128)return;
    const int t=threadIdx.x;
    int k=recent[t];
    if(unsigned(k)>=unsigned(n)||set[k]>=0)k=-1;
    // First occurrence wins. Duplicates neither change their probabilities
    // nor write the same cell simultaneously in the issuing kernel.
    if(k>=0){
        #pragma unroll 4
        for(int j=0;j<t;j++)if(recent[j]==k){k=-1;break;}
    }
    extras[t]=k;
}
template<int Unroll>
__global__ __launch_bounds__(32)
void exact(const U*__restrict__ x,const Packet*__restrict__ full,const Packet*__restrict__ small,
       const int*__restrict__ keys,const int*__restrict__ extras,BF*__restrict__ y,
       int n,int width){
    constexpr int cols=16384;
    int lane=threadIdx.x,g=lane>>2,t=lane&3,r=t*2;
    int tile=blockIdx.x;
    bool dynamic=tile>=width/16;
    int chosen=-1;
    const Packet*table=small;
    if(dynamic){
        chosen=extras[tile-width/16];
        if(unsigned(chosen)>=unsigned(n))return;
        tile=chosen/16;table=full;
    }
    const Packet*row=table+tile*320;
    const U*src=x+(g<7?g:0)*2560+t;
    float4 sum={};
    #pragma unroll Unroll
    for(int j=0;j<320;j++){
        uint4 a=unpack(row+j,lane);
        uint2 v=make_uint2(src[8*j],src[8*j+4]);
        sum=product(a,v,sum);
    }
    int a=dynamic?chosen:keys[tile*16+g];
    int b=dynamic?chosen:keys[tile*16+g+8];
    if((!dynamic||g==(chosen&15))&&unsigned(a)<unsigned(n)){
        y[r*cols+a]=__float2bfloat16_rn(sum.x);
        if(r<6)y[(r+1)*cols+a]=__float2bfloat16_rn(sum.y);
    }
    if((!dynamic||g+8==(chosen&15))&&unsigned(b)<unsigned(n)){
        y[r*cols+b]=__float2bfloat16_rn(sum.z);
        if(r<6)y[(r+1)*cols+b]=__float2bfloat16_rn(sum.w);
    }
}
}
extern "C" int sparse93(const U*x,const Packet*full,const Packet*small,const int*keys,
      const int*set,const int*recent,int*extras,BF*y,int n,int width,int tun,cudaStream_t st){
    if(!x||!full||!small||!keys||!set||!y||(recent&&!extras)||(n!=16384&&n!=14592)||width>n||
        width<256||width%128||uintptr_t(full)%128||uintptr_t(small)%128||uintptr_t(y)%4)return -6;
    if(tun!=8&&tun!=16&&tun!=20&&tun!=32)return -7;
    sample93::blank<<<224,256,0,st>>>(y,recent,set,extras,n);
    const int grid=width/16+(recent?128:0);
    #define CALL(X) case X:sample93::exact<X><<<grid,32,0,st>>>(x,full,small,keys,extras,y,n,width);break;
    switch(tun){CALL(8) CALL(16) CALL(20) CALL(32)}
    #undef CALL
    return cudaPeekAtLastError();
}
