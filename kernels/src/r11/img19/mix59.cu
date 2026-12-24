#include <cuda_bf16.h>
#include <cuda_runtime.h>
using bf=__nv_bfloat16;
constexpr int H=5120;
template<int V>struct alignas(2*V) Unit {bf x[V];};

template<int V,int mode>
__device__ __forceinline__ int addr59(int row){
   if constexpr(mode==1)return row^(row>>5);
   if constexpr(mode==2){int u=row/V;return (row%V)*(1024/V)+(u^(u>>5));}
   if constexpr(mode==3)return row+(row>>5);
   if constexpr(mode==4)return (row%8)*128+row/8;
   return row;
}
template<int V,int Layout,int Early,int Pair>
__global__ __launch_bounds__(1024/V,1)
void mix59(const bf* __restrict__ x,const bf* __restrict__ r,
    const float* __restrict__ post,const float* __restrict__ comb,const float* __restrict__ pre,
    const bf* __restrict__ norm,bf* __restrict__ out,float eps){
    constexpr int T=1024/V;
    const int row=blockIdx.x,t=threadIdx.x;
    __shared__ float shared59[1056],factor;
    Unit<V> val[5],input59[5];float sq[V]={};
    if constexpr(Early){
        #pragma unroll
        for(int i=0;i<5;i++){
            input59[i]=*(const Unit<V>*)(norm+i*1024+t*V);
            if constexpr(V>=2){
                #pragma unroll
                for(int j=0;j<V/2;j++){
                    unsigned x=*(unsigned*)&input59[i].x[j*2];
                    asm volatile("" : "+r"(x));
                    *(unsigned*)&input59[i].x[j*2]=x;
                }
            }
        }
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
        for(int j=0;j<4;++j){
            float a[V];
            #pragma unroll
            for(int p=0;p<V;++p){
                a[p]=__fmul_rn(comb[j],__bfloat162float(old[0].x[p]));
                a[p]=__fmaf_rn(post[j],__bfloat162float(current.x[p]),a[p]);
                #pragma unroll
                for(int k=1;k<4;k++)
                    a[p]=__fmaf_rn(comb[k*4+j],__bfloat162float(old[k].x[p]),a[p]);
            }
            if constexpr(Pair&&V>=2){
                #pragma unroll
                for(int p=0;p<V;p+=2){
                    auto v=__bfloat1622float2(__floats2bfloat162_rn(a[p],a[p+1]));
                    y[p]=__fmaf_rn(pre[j],v.x,y[p]);
                    y[p+1]=__fmaf_rn(pre[j],v.y,y[p+1]);
                }
            }else{
                #pragma unroll
                for(int p=0;p<V;++p)y[p]=__fmaf_rn(pre[j],__bfloat162float(__float2bfloat16_rn(a[p])),y[p]);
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
    for(int p=0;p<V;p++)shared59[addr59<V,Layout>(t*V+p)]=sq[p];
    __syncthreads();
    {
        if(t<32){
            float sum0=0,sum1=0;
            #pragma unroll
            for(int l=0;l<8;l++){
                sum0=__fadd_rn(sum0,shared59[addr59<V,Layout>(t*8+l)]);sum0=__fadd_rn(sum0,shared59[addr59<V,Layout>(t*8+l+512)]);
                sum1=__fadd_rn(sum1,shared59[addr59<V,Layout>(t*8+l+256)]);sum1=__fadd_rn(sum1,shared59[addr59<V,Layout>(t*8+l+768)]);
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
        Unit<V> mult=Early?input59[i]:*(const Unit<V>*)(norm+i*1024+t*V);
        #pragma unroll
        for(int p=0;p<V;p++)val[i].x[p]=__float2bfloat16_rn(__fmul_rn(
            __fmul_rn(__bfloat162float(val[i].x[p]),factor),__bfloat162float(mult.x[p])));
        *(Unit<V>*)(out+row*H+i*1024+t*V)=val[i];
    }
}
extern "C" int verify59(const bf*x,const bf*r,const float*pm,const float*cm,const float*pr,const bf*w,
                    bf*y,int rows,int mode,float eps,cudaStream_t st){
    if(!x||!r||!pm||!cm||!pr||!w||!y||rows<1||rows>8||eps<0)return -1;
    switch(mode){
        case 1:mix59<2,0,0,0><<<rows,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 2:mix59<2,0,0,1><<<rows,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 3:mix59<2,0,1,0><<<rows,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 4:mix59<2,0,1,1><<<rows,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 5:mix59<2,1,0,0><<<rows,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 6:mix59<2,1,0,1><<<rows,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 7:mix59<2,1,1,0><<<rows,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 8:mix59<2,1,1,1><<<rows,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 9:mix59<2,2,0,0><<<rows,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 10:mix59<2,2,0,1><<<rows,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 11:mix59<2,2,1,0><<<rows,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 12:mix59<2,2,1,1><<<rows,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 13:mix59<2,3,0,0><<<rows,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 14:mix59<2,3,0,1><<<rows,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 15:mix59<2,3,1,0><<<rows,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 16:mix59<2,3,1,1><<<rows,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 17:mix59<2,4,0,0><<<rows,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 18:mix59<2,4,0,1><<<rows,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 19:mix59<2,4,1,0><<<rows,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 20:mix59<2,4,1,1><<<rows,512,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 21:mix59<4,0,0,0><<<rows,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 22:mix59<4,0,0,1><<<rows,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 23:mix59<4,0,1,0><<<rows,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 24:mix59<4,0,1,1><<<rows,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 25:mix59<4,1,0,0><<<rows,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 26:mix59<4,1,0,1><<<rows,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 27:mix59<4,1,1,0><<<rows,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 28:mix59<4,1,1,1><<<rows,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 29:mix59<4,2,0,0><<<rows,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 30:mix59<4,2,0,1><<<rows,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 31:mix59<4,2,1,0><<<rows,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 32:mix59<4,2,1,1><<<rows,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 33:mix59<4,3,0,0><<<rows,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 34:mix59<4,3,0,1><<<rows,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 35:mix59<4,3,1,0><<<rows,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 36:mix59<4,3,1,1><<<rows,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 37:mix59<4,4,0,0><<<rows,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 38:mix59<4,4,0,1><<<rows,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 39:mix59<4,4,1,0><<<rows,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 40:mix59<4,4,1,1><<<rows,256,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 41:mix59<1,0,1,0><<<rows,1024,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 42:mix59<1,1,1,0><<<rows,1024,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 43:mix59<1,2,1,0><<<rows,1024,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 44:mix59<1,3,1,0><<<rows,1024,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 45:mix59<1,4,1,0><<<rows,1024,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 46:mix59<8,0,1,0><<<rows,128,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 47:mix59<8,0,1,1><<<rows,128,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 48:mix59<8,2,1,0><<<rows,128,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 49:mix59<8,2,1,1><<<rows,128,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 50:mix59<8,4,1,0><<<rows,128,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        case 51:mix59<8,4,1,1><<<rows,128,0,st>>>(x,r,pm,cm,pr,w,y,eps);break;
        default:return -3;
    }
    #undef GO
    return int(cudaPeekAtLastError());
}
