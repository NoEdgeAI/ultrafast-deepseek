#include <cuda_bf16.h>
#include <cuda_runtime.h>
using bf=__nv_bfloat16;
constexpr int H=5120;
template<int V>struct alignas(2*V) Unit {bf x[V];};

#include <cuda/atomic>
// 64 independent partials. The original pairs are formed by combining
// channel b, then b+512, for the 8 ascending positions in each group.
struct alignas(128) Work {float inner[64];unsigned hits;unsigned unexpected;};
static_assert(sizeof(Work)==384);
template<int V,int Parts,int Load,int Split>
__global__ __launch_bounds__(1024/(V*Parts),1)
void run210(const bf* __restrict__ x,const bf* __restrict__ r,
    const float* __restrict__ post,const float* __restrict__ comb,const float* __restrict__ pre,
    const bf* __restrict__ norm,bf* __restrict__ out,Work* __restrict__ scratch,int m,float eps){
    constexpr int T=1024/(V*Parts),half=512/Parts,N=64/Parts;
    const int t=threadIdx.x, row=Split?blockIdx.x%m:blockIdx.x/Parts;
    const int sub=Split?blockIdx.x/m:blockIdx.x%Parts;
    const int pos=t*V,delta=sub*half+pos%half+(pos>=half?512:0);
    Work& q=scratch[row];
    float sq[V]={};
    __shared__ float ss[1024/Parts];
    __shared__ unsigned last;
    __shared__ float factor;
    post+=row*4;pre+=row*4;comb+=row*16;
    #pragma unroll
    for(int i=0;i<5;i++){
        const int off=row*H+i*1024+delta;
        Unit<V> current=*(const Unit<V>*)(x+off),old[4];
        #pragma unroll
        for(int j=0;j<4;j++)old[j]=*(const Unit<V>*)(r+row*4*H+H*j+i*1024+delta);
        Unit<V> part;float y[V]={};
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
            bf a=__float2bfloat16_rn(y[p]);part.x[p]=a;
            float b=__bfloat162float(a);
            sq[p]=__fmaf_rn(b,b,sq[p]);
        }
        *(Unit<V>*)(out+off)=part;
    }

    #pragma unroll
    for(int i=0;i<V;i++)ss[pos+i]=sq[i];
    __syncthreads();
    if(t<N){
        float v=0.0f;
        #pragma unroll
        for(int j=0;j<8;j++){
            v=__fadd_rn(v,ss[t*8+j]);v=__fadd_rn(v,ss[t*8+j+half]);
        }
        q.inner[sub*N+t]=v;
    }
    __syncthreads();
    if(!t){
        cuda::atomic_ref<unsigned,cuda::thread_scope_device> c(q.hits);
        unsigned v=c.fetch_add(1u,cuda::memory_order_acq_rel);
        if(v>=Parts)atomicExch(&q.unexpected,1u);
        last=v==Parts-1;
        if(last)c.store(0u,cuda::memory_order_release);
    }
    __syncthreads();
    if(!last)return;
    constexpr int Count=H/T/8;
    static_assert(Count*8*T==H);
    Unit<8> vals[Count],weights[Count];
    if constexpr(Load==1){
        #pragma unroll
        for(int j=0;j<Count;j++){
            int k=(j*T+t)*8;
            vals[j]=*(const Unit<8>*)(out+row*H+k);
            weights[j]=*(const Unit<8>*)(norm+k);
        }
    }
    if(t<32){
        float v=__fadd_rn(q.inner[t],q.inner[t+32]);
        #pragma unroll
        for(int k=16;k>0;k>>=1)v=__fadd_rn(v,__shfl_xor_sync(0xffffffffu,v,k));
        if(!t)factor=rsqrtf(__fadd_rn(__fdiv_rn(v,float(H)),eps));
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<Count;j++){
        const int k=(j*T+t)*8;
        Unit<8> a=Load?vals[j]:*(const Unit<8>*)(out+row*H+k);
        Unit<8> b=Load?weights[j]:*(const Unit<8>*)(norm+k);
        #pragma unroll
        for(int p=0;p<8;p++)a.x[p]=__float2bfloat16_rn(__fmul_rn(
          __fmul_rn(__bfloat162float(a.x[p]),factor),__bfloat162float(b.x[p])));
        *(Unit<8>*)(out+row*H+k)=a;
    }
}
extern "C" int op210(const bf*x,const bf*r,const float*pm,const float*cm,const float*pr,
      const bf*w,bf*y,Work*work,int m,int mode,float eps,cudaStream_t st){
   if(!x||!r||!pm||!cm||!pr||!w||!y||!work||m<4||m>8||eps<=0||uintptr_t(work)%128)return -11;
   switch(mode){
    case 0:run210<4,2,0,0><<<m*2,128,0,st>>>(x,r,pm,cm,pr,w,y,work,m,eps);break;
    case 1:run210<4,2,1,0><<<m*2,128,0,st>>>(x,r,pm,cm,pr,w,y,work,m,eps);break;
    case 2:run210<4,2,0,1><<<m*2,128,0,st>>>(x,r,pm,cm,pr,w,y,work,m,eps);break;
    case 3:run210<4,2,1,1><<<m*2,128,0,st>>>(x,r,pm,cm,pr,w,y,work,m,eps);break;
    case 4:run210<2,4,0,0><<<m*4,128,0,st>>>(x,r,pm,cm,pr,w,y,work,m,eps);break;
    case 5:run210<2,4,1,0><<<m*4,128,0,st>>>(x,r,pm,cm,pr,w,y,work,m,eps);break;
    case 6:run210<2,4,0,1><<<m*4,128,0,st>>>(x,r,pm,cm,pr,w,y,work,m,eps);break;
    case 7:run210<2,4,1,1><<<m*4,128,0,st>>>(x,r,pm,cm,pr,w,y,work,m,eps);break;
    case 8:run210<4,4,0,0><<<m*4,64,0,st>>>(x,r,pm,cm,pr,w,y,work,m,eps);break;
    case 9:run210<4,4,1,0><<<m*4,64,0,st>>>(x,r,pm,cm,pr,w,y,work,m,eps);break;
    case 10:run210<4,4,0,1><<<m*4,64,0,st>>>(x,r,pm,cm,pr,w,y,work,m,eps);break;
    case 11:run210<4,4,1,1><<<m*4,64,0,st>>>(x,r,pm,cm,pr,w,y,work,m,eps);break;
    case 12:run210<1,8,0,0><<<m*8,128,0,st>>>(x,r,pm,cm,pr,w,y,work,m,eps);break;
    case 13:run210<1,8,1,0><<<m*8,128,0,st>>>(x,r,pm,cm,pr,w,y,work,m,eps);break;
    case 14:run210<1,8,0,1><<<m*8,128,0,st>>>(x,r,pm,cm,pr,w,y,work,m,eps);break;
    case 15:run210<1,8,1,1><<<m*8,128,0,st>>>(x,r,pm,cm,pr,w,y,work,m,eps);break;
    case 16:run210<2,8,0,0><<<m*8,64,0,st>>>(x,r,pm,cm,pr,w,y,work,m,eps);break;
    case 17:run210<2,8,1,0><<<m*8,64,0,st>>>(x,r,pm,cm,pr,w,y,work,m,eps);break;
    case 18:run210<2,8,0,1><<<m*8,64,0,st>>>(x,r,pm,cm,pr,w,y,work,m,eps);break;
    case 19:run210<2,8,1,1><<<m*8,64,0,st>>>(x,r,pm,cm,pr,w,y,work,m,eps);break;
    default:return -17;
   }
   return int(cudaPeekAtLastError());
}
