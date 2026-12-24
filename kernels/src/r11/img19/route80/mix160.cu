#include <cuda_bf16.h>
#include <cuda_runtime.h>
using bf=__nv_bfloat16;
constexpr int H=5120;
template<int V>struct alignas(2*V) Unit {bf x[V];};
template<int W,int Layout>
__device__ __forceinline__ int pos160(int i){
    if constexpr(!Layout)return i;
    const int s=i&7,group=(i>>3)&31;
    return (i&768)+s*32+(group^(Layout==2?(s/W)*(4*W):0));
}
template<int V,int READ,int REDUCE,int Layout>
__global__ __launch_bounds__(1024/V,1)
void mix160(const bf* __restrict__ x,const bf* __restrict__ r,
    const float* __restrict__ post,const float* __restrict__ comb,const float* __restrict__ pre,
    const bf* __restrict__ norm,bf* __restrict__ out,float eps){
    constexpr int T=1024/V;
    const int row=blockIdx.x,t=threadIdx.x;
    __shared__ float ss[1024],inner[64],factor;
    Unit<V> val[5],weights[5];float sq[V]={};
    if constexpr(READ==1){
       #pragma unroll
       for(int i=0;i<5;i++)weights[i]=*(const Unit<V>*)(norm+i*1024+t*V);
    }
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
    for(int p=0;p<V;p++)ss[pos160<V,Layout>(t*V+p)]=sq[p];
    __syncthreads();
    if constexpr(READ==2){
       #pragma unroll
       for(int i=0;i<5;i++)weights[i]=*(const Unit<V>*)(norm+i*1024+t*V);
    }
    if constexpr(REDUCE==0){
        if(t<64){
            float sum=0;
            #pragma unroll
            for(int l=0;l<8;l++){
                sum=__fadd_rn(sum,ss[pos160<V,Layout>(t*8+l)]);
                sum=__fadd_rn(sum,ss[pos160<V,Layout>(t*8+l+512)]);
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
                sum0=__fadd_rn(sum0,ss[pos160<V,Layout>(t*8+l)]);sum0=__fadd_rn(sum0,ss[pos160<V,Layout>(t*8+l+512)]);
                sum1=__fadd_rn(sum1,ss[pos160<V,Layout>(t*8+l+256)]);sum1=__fadd_rn(sum1,ss[pos160<V,Layout>(t*8+l+768)]);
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
        Unit<V> mult=READ?weights[i]:*(const Unit<V>*)(norm+i*1024+t*V);
        #pragma unroll
        for(int p=0;p<V;p++)val[i].x[p]=__float2bfloat16_rn(__fmul_rn(
            __fmul_rn(__bfloat162float(val[i].x[p]),factor),__bfloat162float(mult.x[p])));
        *(Unit<V>*)(out+row*H+i*1024+t*V)=val[i];
    }
}

extern "C" int op160(const bf*x,const bf*r,const float*pm,const float*cm,const float*pr,const bf*w,bf*y,
                       int m,int mode,float eps,cudaStream_t st){
   if(!x||!r||!pm||!cm||!pr||!w||!y||m<4||m>8||eps<=0)return -11;
   switch(mode){
    case 0:mix160<4,0,1,0><<<m,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 1:mix160<4,0,0,1><<<m,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 2:mix160<4,0,0,2><<<m,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 3:mix160<4,0,1,1><<<m,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 4:mix160<4,0,1,2><<<m,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 5:mix160<4,1,0,1><<<m,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 6:mix160<4,1,0,2><<<m,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 7:mix160<4,1,1,1><<<m,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 8:mix160<4,1,1,2><<<m,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 9:mix160<4,2,0,1><<<m,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 10:mix160<4,2,0,2><<<m,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 11:mix160<4,2,1,1><<<m,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 12:mix160<4,2,1,2><<<m,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 13:mix160<2,0,0,1><<<m,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 14:mix160<2,0,0,2><<<m,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 15:mix160<2,0,1,1><<<m,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 16:mix160<2,0,1,2><<<m,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 17:mix160<2,1,0,1><<<m,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 18:mix160<2,1,0,2><<<m,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 19:mix160<2,1,1,1><<<m,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 20:mix160<2,1,1,2><<<m,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 21:mix160<2,2,0,1><<<m,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 22:mix160<2,2,0,2><<<m,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 23:mix160<2,2,1,1><<<m,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 24:mix160<2,2,1,2><<<m,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 25:mix160<8,0,0,1><<<m,128,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 26:mix160<8,0,0,2><<<m,128,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 27:mix160<8,0,1,1><<<m,128,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 28:mix160<8,0,1,2><<<m,128,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 29:mix160<8,1,0,1><<<m,128,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 30:mix160<8,1,0,2><<<m,128,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 31:mix160<8,1,1,1><<<m,128,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 32:mix160<8,1,1,2><<<m,128,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 33:mix160<8,2,0,1><<<m,128,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 34:mix160<8,2,0,2><<<m,128,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 35:mix160<8,2,1,1><<<m,128,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    case 36:mix160<8,2,1,2><<<m,128,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
    default:return -1;
   }
   return int(cudaPeekAtLastError());
}
