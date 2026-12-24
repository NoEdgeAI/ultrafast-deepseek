// Work partition study for the real SM89 delayed mHC collapse and RMS.
// Only the ownership of columns is different. Arithmetic follows quick17/14.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda/atomic>
#include <stdint.h>
namespace panel311 {
constexpr int H=5120;
using bf=__nv_bfloat16;
template<int V> struct alignas(2*V) Vec{bf x[V];};
struct alignas(128) State {
    unsigned completed[32];
    float partial[8][64];
    bf activation[8][H];
};
template<int T,int V,int Method>
__device__ __forceinline__ void finish(bf* out,const bf* w,State* st,int row,float eps){
    constexpr int W=(H/V+T-1)/T;
    static_assert(T%32==0);
    __shared__ float inv;
    const int t=threadIdx.x;
    Vec<V> x[W],weight[W];
    if constexpr(Method&1){
        #pragma unroll
        for(int b=0;b<W;b++){
            int k=(b*T+t)*V;
            if(k<H){
                x[b]=*reinterpret_cast<Vec<V>*>(st->activation[row]+k);
                weight[b]=*reinterpret_cast<const Vec<V>*>(w+k);
            }
        }
    }
    float f=0;
    if((Method&2)||t<32){
        const int lane=t&31;
        float a=__fadd_rn(st->partial[row][lane],st->partial[row][32+lane]);
        #pragma unroll
        for(int step=16;step>0;step>>=1)a=__fadd_rn(a,__shfl_xor_sync(0xffffffffu,a,step));
        f=rsqrtf(__fadd_rn(__fdiv_rn(a,float(H)),eps));
        if constexpr(Method&2)f=__shfl_sync(0xffffffffu,f,0);
        else if(!t)inv=f;
    }
    if constexpr(!(Method&2)){__syncthreads();f=inv;}
    #pragma unroll
    for(int b=0;b<W;b++){
        int k=(b*T+t)*V;
        if(k<H){
            Vec<V> a,v,y;
            if constexpr(Method&1){a=x[b];v=weight[b];}
            else{
                a=*reinterpret_cast<Vec<V>*>(st->activation[row]+k);
                v=*reinterpret_cast<const Vec<V>*>(w+k);
            }
            #pragma unroll
            for(int j=0;j<V;j++)y.x[j]=__float2bfloat16_rn(__fmul_rn(
                 __fmul_rn(__bfloat162float(a.x[j]),f),__bfloat162float(v.x[j])));
            *reinterpret_cast<Vec<V>*>(out+row*H+k)=y;
        }
    }
}
template<int T,int Method> __global__ __launch_bounds__(T)
void final_only(bf* y,const bf* w,State* state,float eps){
    finish<T,8,Method>(y,w,state,blockIdx.x,eps);
}
template<int V,int S,int Method>
__global__ __launch_bounds__(1024/V/S,1)
void parts(const bf* __restrict__ x,const bf* __restrict__ r,const float* __restrict__ post,
  const float* __restrict__ comb,const float* __restrict__ pre,const bf* __restrict__ w,
  bf* __restrict__ out,State* st,float eps){
    constexpr int Stride=512/S,T=1024/V/S;
    static_assert(T%32==0&&T>=32&&T<=512&&(S&(S-1))==0);
    const int row=blockIdx.x/S,block=blockIdx.x%S,t=threadIdx.x;
    const int col=block*Stride+((t*V)%Stride)+(t>=T/2?512:0);
    __shared__ float ss[2*Stride];
    __shared__ unsigned last;
    post+=row*4;pre+=row*4;comb+=row*16;
    float sq[V]={};
    #pragma unroll
    for(int i=0;i<5;i++){
        int k=i*1024+col;
        Vec<V> v=*reinterpret_cast<const Vec<V>*>(x+row*H+k),z[4],y;
        #pragma unroll
        for(int j=0;j<4;j++)z[j]=*reinterpret_cast<const Vec<V>*>(r+row*4*H+j*H+k);
        #pragma unroll
        for(int p=0;p<V;p++){
            float total=0;
            #pragma unroll
            for(int j=0;j<4;j++){
                float h=__fmul_rn(comb[j],__bfloat162float(z[0].x[p]));
                h=__fmaf_rn(post[j],__bfloat162float(v.x[p]),h);
                #pragma unroll
                for(int n=1;n<4;n++)h=__fmaf_rn(comb[n*4+j],__bfloat162float(z[n].x[p]),h);
                total=__fmaf_rn(pre[j],__bfloat162float(__float2bfloat16_rn(h)),total);
            }
            bf a=__float2bfloat16_rn(total);y.x[p]=a;
            float b=__bfloat162float(a);
            sq[p]=__fmaf_rn(b,b,sq[p]);
        }
        *reinterpret_cast<Vec<V>*>(st->activation[row]+k)=y;
    }
    #pragma unroll
    for(int j=0;j<V;j++)ss[t*V+j]=sq[j];
    __syncthreads();
    if(t<Stride/8){
        float partial=0;
        #pragma unroll
        for(int k=0;k<8;k++){
            partial=__fadd_rn(partial,ss[t*8+k]);
            partial=__fadd_rn(partial,ss[Stride+t*8+k]);
        }
        st->partial[row][block*(Stride/8)+t]=partial;
    }
    if constexpr(Method>=0){
        // All blocks may retire immediately. The final arrival acquires
        // the release sequence, then the CTA computes the normalized row.
        __syncthreads();
        if(!t){
            cuda::atomic_ref<unsigned,cuda::thread_scope_device> arrivals(st->completed[row]);
            last=arrivals.fetch_add(1,cuda::memory_order_acq_rel)==S-1;
            if(last)arrivals.store(0,cuda::memory_order_release);
        }
        __syncthreads();
        if(last)finish<T,8,Method>(out,w,st,row,eps);
    }
}
template<int V,int S>
cudaError_t launch(int m,const bf*x,const bf*r,const float*post,const float*comb,const float*pre,
    const bf*w,bf*y,State*st,int style,float eps,cudaStream_t stream){
    constexpr int T=1024/V/S;
    #define RUN311(C) parts<V,S,C><<<m*S,T,0,stream>>>(x,r,post,comb,pre,w,y,st,eps)
    switch(style){
        case 0: RUN311(0);break;
        case 1: RUN311(1);break;
        case 2: RUN311(2);break;
        case 3: RUN311(3);break;
        case 4: RUN311(-1);final_only<256,1><<<m,256,0,stream>>>(y,w,st,eps);break;
        case 5: RUN311(-1);final_only<320,3><<<m,320,0,stream>>>(y,w,st,eps);break;
        default:return cudaErrorInvalidValue;
    }
    #undef RUN311
    return cudaPeekAtLastError();
}
}
extern "C" int scratch311(){return int(sizeof(panel311::State));}
extern "C" int test311(const panel311::bf*x,const panel311::bf*r,const float*post,const float*comb,
 const float*pre,const panel311::bf*w,panel311::bf*y,panel311::State*st,int m,int id,float eps,cudaStream_t stream){
    if(!x||!r||!post||!comb||!pre||!w||!y||!st||m<4||m>8||id<1||id>60||eps<0)return -1;
    if(((uintptr_t(x)|uintptr_t(r)|uintptr_t(w)|uintptr_t(y))&15u)||(uintptr_t(st)&127u))return -2;
    #define PICK311(I,V,S) if((id-1)/6==I)return int(panel311::launch<V,S>(m,x,r,post,comb,pre,w,y,st,(id-1)%6,eps,stream))
    PICK311(0,1,2);PICK311(1,1,4);PICK311(2,1,8);PICK311(3,1,16);
    PICK311(4,2,2);PICK311(5,2,4);PICK311(6,2,8);
    PICK311(7,4,2);PICK311(8,4,4);PICK311(9,4,8);
    return -3;
}
