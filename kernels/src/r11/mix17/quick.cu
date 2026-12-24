#include <cuda_bf16.h>
#include <cuda_runtime.h>
using bf=__nv_bfloat16;
constexpr int H=5120;
template<int V>struct alignas(2*V) Unit {bf x[V];};
template<int V,int KEEP,int REDUCE>
__global__ __launch_bounds__(1024/V,1)
void mix17(const bf* __restrict__ x,const bf* __restrict__ r,
    const float* __restrict__ post,const float* __restrict__ comb,const float* __restrict__ pre,
    const bf* __restrict__ norm,bf* __restrict__ out,float eps){
    constexpr int T=1024/V;
    const int row=blockIdx.x,t=threadIdx.x;
    __shared__ float ss[1024],inner[64],factor;
    Unit<V> val[5];float sq[V]={};
    post+=row*4;pre+=row*4;comb+=row*16;
    #pragma unroll
    for(int i=0;i<5;i++){
        const int off=row*H+i*1024+t*V;
        Unit<V> current=*(const Unit<V>*)(x+off),old[4];
        #pragma unroll
        for(int j=0;j<4;j++)old[j]=*(const Unit<V>*)(r+row*4*H+H*j+i*1024+t*V);
        float y[V]={};
        #pragma unroll
        for(int j=0;j<4;j++){
            #pragma unroll
            for(int p=0;p<V;p++){
                // Match the qualified late9 SM89 binary, including its first
                // rounded multiply prior to the fused post contribution.
                float a=__fmul_rn(comb[j],__bfloat162float(old[0].x[p]));
                a=__fmaf_rn(post[j],__bfloat162float(current.x[p]),a);
                #pragma unroll
                for(int k=1;k<4;k++)a=__fmaf_rn(comb[k*4+j],__bfloat162float(old[k].x[p]),a);
                y[p]=__fmaf_rn(pre[j],__bfloat162float(__float2bfloat16_rn(a)),y[p]);
            }
        }
        #pragma unroll
        for(int p=0;p<V;p++){
            bf a=__float2bfloat16_rn(y[p]);val[i].x[p]=a;
            float b=__bfloat162float(a);
            sq[p]=__fmaf_rn(b,b,sq[p]);
        }
    }
    #pragma unroll
    for(int p=0;p<V;p++)ss[t*V+p]=sq[p];
    __syncthreads();
    if constexpr(REDUCE==0){
        if(t<64){
            float sum=0;
            #pragma unroll
            for(int l=0;l<8;l++){
                sum=__fadd_rn(sum,ss[t*8+l]);
                sum=__fadd_rn(sum,ss[t*8+l+512]);
            }
            inner[t]=sum;
        }
        __syncthreads();
        if(t<32){
            float v=__fadd_rn(inner[t],inner[t+32]);
            #pragma unroll
            for(int shift=16;shift>0;shift>>=1)v=__fadd_rn(v,__shfl_xor_sync(0xffffffffu,v,shift));
            float z=__fadd_rn(__fdiv_rn(v,float(H)),eps);
            if(!t)factor=rsqrtf(z);
        }
    }else{
        if(t<32){
            float sum0=0,sum1=0;
            #pragma unroll
            for(int l=0;l<8;l++){
                sum0=__fadd_rn(sum0,ss[t*8+l]);sum0=__fadd_rn(sum0,ss[t*8+l+512]);
                sum1=__fadd_rn(sum1,ss[t*8+l+256]);sum1=__fadd_rn(sum1,ss[t*8+l+768]);
            }
            float v=__fadd_rn(sum0,sum1);
            #pragma unroll
            for(int shift=16;shift>0;shift>>=1)v=__fadd_rn(v,__shfl_xor_sync(0xffffffffu,v,shift));
            float z=__fadd_rn(__fdiv_rn(v,float(H)),eps);
            if(!t)factor=rsqrtf(z);
        }
    }
    __syncthreads();
    #pragma unroll
    for(int i=0;i<5;i++){
        Unit<V> mult=*(const Unit<V>*)(norm+i*1024+t*V);
        #pragma unroll
        for(int p=0;p<V;p++)val[i].x[p]=__float2bfloat16_rn(__fmul_rn(
            __fmul_rn(__bfloat162float(val[i].x[p]),factor),__bfloat162float(mult.x[p])));
        *(Unit<V>*)(out+row*H+i*1024+t*V)=val[i];
    }
}
extern "C" int fast17(const bf*x,const bf*r,const float*pm,const float*cm,const float*pr,const bf*w,
                    bf*y,int rows,int mode,float eps,cudaStream_t st){
    if(!x||!r||!pm||!cm||!pr||!w||!y||rows<1||rows>8||eps<0)return -1;
    #define GO(V,R) case V+10*R: mix17<V,1,R><<<rows,1024/V,0,st>>>(x,r,pm,cm,pr,w,y,eps);break
    switch(mode){
        GO(1,0);GO(2,0);GO(4,0);GO(8,0);GO(1,1);GO(2,1);GO(4,1);GO(8,1);
        default:return -3;
    }
    #undef GO
    return int(cudaPeekAtLastError());
}
