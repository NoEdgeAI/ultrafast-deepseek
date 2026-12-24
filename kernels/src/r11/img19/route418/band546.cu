// Exact ordered router. Split K writes FP32 pieces in layout 4.
// Reduce in sequence before nonlinear transform. No rank approximation.
// The final comparison examines all 384 expert scores.
#include <cuda_runtime.h>
#include <cstdint>
#include <climits>
#include <cmath>
#include <cuda/atomic>
#include <cuda_fp8.h>
#include <cuda_bf16.h>
namespace scope546 {
constexpr unsigned FULL=0xffffffffu;
__device__ __forceinline__ int code(float a){
    int u=__float_as_int(isnan(a)?-1.e30f:(a==0.f?0.f:a));
    return u^((u>>31)&0x7fffffff);
}
__device__ __forceinline__ float weight(float s){
    float x=__fadd_rn(fmaxf(s,0.f),log1pf(expf(-fabsf(s)))),out;
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(out):"f"(x));return out;
}
__device__ __forceinline__ float scaled(float x,float sum){
    float ratio,divisor=sum>0.f?sum:1.f;
    asm("div.full.f32 %0, %1, %2;":"=f"(ratio):"f"(1.5f),"f"(divisor));
    return __fmul_rn(x,ratio);
}
template<typename ID>
__device__ __forceinline__ void finish(const int*choice,const float*values,float*coef,ID*top){
    int t=threadIdx.x&31;
    int best=t<6?choice[t]:0;
    float v=t<6?values[best]:0.f,total=v;
    #pragma unroll
    for(int p=4;p;p>>=1)total=__fadd_rn(total,__shfl_xor_sync(FULL,total,p));
    if(t<6){coef[t]=scaled(v,total);top[t]=ID(best);}
}
template<int Groups,int Style,typename ID>
__device__ __forceinline__ void all(const float*__restrict__ tmp,float*__restrict__ dst,
      const float*__restrict__ original,const float*__restrict__ other,
      const ID*__restrict__ input,float*__restrict__ coeff,ID*__restrict__ selected,int image,int row){
    constexpr int T=384/Groups;
    static_assert(T%32==0);
    const int t=threadIdx.x%T,l=t&31;
    tmp+=row*6144;dst+=row*384;
    const float* b=original;
    if(other){
       const ID code0=input[row];
       if(code0>=image&&code0<image+5)b=other;
    }
    __shared__ float allValues[8][384];
    __shared__ int allKeys[8][384],allPicked[8][6];
    float* values=allValues[row];
    int* keys=allKeys[row];
    int* picked=allPicked[row];
    #pragma unroll
    for(int i=0;i<Groups;i++){
        int j=t+i*T;
        float p=0.f;
        #pragma unroll
        for(int k=0;k<16;k++)p=__fadd_rn(p,tmp[j+384*k]);
        dst[j]=p;
        float y=weight(p);
        values[j]=y;
        int key=code(__fadd_rn(y,b[j]));
        keys[j]=key;
    }
    __syncthreads();
    if(t>=32)return;
    int list[12];
    #pragma unroll
    for(int q=0;q<12;q++)list[q]=keys[q*32+l];
    if constexpr(Style!=0){
        // A signed-monotone 32 bit key. The difference to the maximum
        // is evaluated with unsigned subtraction and cannot wrap twice.
        int peak=INT_MIN;
        #pragma unroll
        for(int q=0;q<12;q++)peak=max(peak,list[q]);
        peak=__reduce_max_sync(FULL,peak);
        unsigned x[12];
        #pragma unroll
        for(int q=0;q<12;q++){
            unsigned d=unsigned(peak)-unsigned(list[q]);
            unsigned id=q*32+l;
            if constexpr(Style==1||Style==3){
                x[q]=d<8388608u ? ~((d<<9)|id) : 0u;
            }else{
                // Keep the full target order in range. Only
                // candidates in range carry an index.
                x[q]=((8388608u-min(8388608u,d))!=0u)? ((~d<<9)|(511u-id)):0u;
            }
        }
        unsigned win=0;
        #pragma unroll
        for(int a=0;a<6;a++){
            unsigned k=0;
            #pragma unroll
            for(int q=0;q<12;q++)k=max(k,x[q]);
            win=__reduce_max_sync(FULL,k);
            unsigned id=(~win)&511u;
            // When one of the six is missing, all six are replaced
            // by the complete 32 bit path below, before finish().
            if(l==a)picked[a]=int(id);
            #pragma unroll
            for(int q=0;q<12;q++){
                if constexpr(Style==3){
                    if(q*32+l==id)x[q]=0u;
                }else if(x[q]==win)x[q]=0u;
            }
        }
        if(win!=0u){
            __syncwarp();
            finish<ID>(picked,values,coeff+row*6,selected+row*6);
            return;
        }
        __syncwarp();
    }
    {
        #pragma unroll
        for(int a=0;a<6;a++){
            int k=INT_MIN;
            #pragma unroll
            for(int q=0;q<12;q++)k=max(k,list[q]);
            int win=__reduce_max_sync(FULL,k);
            int ix=384;
            #pragma unroll
            for(int q=0;q<12;q++)ix=min(ix,list[q]==win?q*32+l:384);
            int id=__reduce_min_sync(FULL,ix);
            if(l==a)picked[a]=id;
            #pragma unroll
            for(int q=0;q<12;q++)if(q*32+l==id)list[q]=INT_MIN;
        }
    }
    __syncwarp();
    finish<ID>(picked,values,coeff+row*6,selected+row*6);
}
struct RouteBook18 {
    int* counts;
    int* order;
    const int* prior;
    const int* enabled;
    int decay;
    int amount;
};
static_assert(sizeof(RouteBook18)==40,"descriptor ABI");
__device__ __forceinline__ uint4 convert_qdq(uint4 v) {
    unsigned peak=0;
    #pragma unroll
    for(int i=0;i<8;i++)peak=max(peak,(unsigned)reinterpret_cast<unsigned short*>(&v)[i]&32767u);
    peak=max(peak,__shfl_xor_sync(~0u,peak,1));
    peak=max(peak,__shfl_xor_sync(~0u,peak,2));
    int se=max(105,int(peak>>7)-8+int((peak&127)>96));
    float inverse=__int_as_float((254-se)<<23);
    float scale=__int_as_float(se<<23);
    uint4 out;
    #pragma unroll
    for(int j=0;j<4;j++){
        auto pair=__bfloat1622float2(reinterpret_cast<__nv_bfloat162*>(&v)[j]);
        pair.x*=inverse;pair.y*=inverse;
        auto packed=__nv_cvt_float2_to_fp8x2(pair,__NV_SATFINITE,__NV_E4M3);
        __half2 h=__nv_cvt_fp8x2_to_halfraw2(packed,__NV_E4M3);
        auto deq=__half22float2(h);
        reinterpret_cast<__nv_bfloat162*>(&out)[j]=__floats2bfloat162_rn(deq.x*scale,deq.y*scale);
    }
    return out;
}

// Derive exactly the ordered history and routed rows from two incidence
// masks per expert. Each ID occurs at most once per row. No spin or
// partial completion is permitted; only the final arrival groups rows.
using U=unsigned;
template<int Kind,int Gather>
__device__ __forceinline__ void arrange(const int* route,int* ids,int* experts,int* used,
                                        const int n,RouteBook18 b){
    int t=threadIdx.x,l=t&31,w=t/32;
    __shared__ U words[12];
    __shared__ U bits[384][2];
    __shared__ U temp[384];
    __shared__ U top[4];
    if(t<12)words[t]=0;
    #pragma unroll
    for(int r=0;r<3;r++){
        int i=r*128+t;
        if(i<384){bits[i][0]=0;bits[i][1]=0;}
        if(t<128&&i<n*8)ids[i]=n;
    }
    if(t<n)experts[t]=-1;
    __syncthreads();
    const int e=t<n?reinterpret_cast<const volatile int*>(route)[t]:-1;
    if(unsigned(e)<384u){
        atomicOr(words+(e>>5),1u<<(e&31));
        atomicOr(&bits[e][w],1u<<l);
    }
    __syncthreads();
    if(t<64){
        U bucket=unsigned(e)<384u?unsigned(e)>>5:0;
        int first=0;
        if constexpr(Gather==0){
            int x=l<12?__popc(words[l]):0;
            #pragma unroll
            for(int q=1;q<16;q*=2){
                int y=__shfl_up_sync(FULL,x,q);
                if(l>=q)x+=y;
            }
            if(t==11)*used=x*8;
            int prev=__shfl_sync(FULL,x,bucket?bucket-1:0);
            first=bucket?prev:0;
        }else{
            int total=0;
            #pragma unroll
            for(int r=0;r<12;r++){
                U z=__popc(words[r]);
                total+=z;first+=r<bucket?z:0;
            }
            if(t==0)*used=total*8;
        }
        if(t<n&&unsigned(e)<384u){
            int y=first+__popc(words[bucket]&((1u<<(e&31))-1u));
            int prior=(w?__popc(bits[e][0]):0)+__popc(bits[e][w]&((1u<<l)-1u));
            if(!prior)experts[y]=e;
            if(prior<8)ids[8*y+prior]=t;
        }
    }
    if(!*b.enabled)return;
    U score[3]={};
    if(t<128){
    #pragma unroll
    for(int r=0;r<3;r++){
        const int j=t+128*r;
        const U count=__popc(bits[j][0])+__popc(bits[j][1]);
        U h=(U(b.decay)*U(b.counts[j])>>2)+8u*count;
        b.counts[j]=int(h);
        U k=((U(b.prior[j])+h*U(b.amount))<<9)|(383u-j);
        score[r]=k;
        if constexpr(Kind!=0)temp[j]=k;
    }
    }
    static_assert(Kind==1||Kind==2);
    if constexpr(Kind==0){
        #pragma unroll
        for(int i=0;i<8;i++){
            U x=__reduce_max_sync(FULL,max(score[0],max(score[1],score[2])));
            if(!l)top[w]=x;
            __syncthreads();
            U y=max(max(top[0],top[1]),max(top[2],top[3]));
            __syncthreads();
            if(!t)b.order[i]=383-int(y&511u);
            #pragma unroll
            for(int r=0;r<3;r++)if(score[r]==y)score[r]=0;
        }
    }else{
        __syncthreads();
        if(w)return;
        U a[12];
        #pragma unroll
        for(int j=0;j<12;j++)a[j]=temp[j*32+l];
        #pragma unroll
        for(int k=0;k<8;k+=Kind==1?1:2){
            U best=0,second=0;
            #pragma unroll
            for(int j=0;j<12;j++){
                if constexpr(Kind==2)second=max(second,min(a[j],best));
                best=max(a[j],best);
            }
            U win=__reduce_max_sync(FULL,best),next=0;
            if constexpr(Kind==2)next=__reduce_max_sync(FULL,best==win?second:best);
            if(!l){
                b.order[k]=383-int(win&511);
                if constexpr(Kind==2)b.order[k+1]=383-int(next&511);
            }
            #pragma unroll
            for(int j=0;j<12;j++)if(a[j]==win||(Kind==2&&a[j]==next))a[j]=0;
        }
    }
}
template<int Groups,int Kind,int Order>
__global__ __launch_bounds__(8*(384/Groups),1) void joined(const float* tmp,float*y,const float*b,const float*vb,
 const int*tok,float*p,int*route,int*ids,int*experts,int*count,const uint4*x,uint4*dst,int m,int image,
 RouteBook18 history,U*pending){
    constexpr int T=384/Groups;
    if(int(blockIdx.x)!=(Order?int(gridDim.x)-1:0)){
       const int vec=(int(blockIdx.x)-int(!Order))*int(blockDim.x)+int(threadIdx.x);
       if(unsigned(vec)<unsigned(640*m))dst[vec]=convert_qdq(x[vec]);
       return;
    }
    const int row=int(threadIdx.x)/T;
    all<Groups,1,int>(tmp,y,b,vb,tok,p,route,image,row);
    __syncthreads();
    arrange<Kind,0>(route,ids,experts,count,6*m,history);
}
}
extern "C" int finish546(const float*tmp,float*y,const float*b,const float*vb,const int*tok,
        float*p,int*route,int*ids,int*experts,int*count,const uint4*x,uint4*dst,
        const scope546::RouteBook18*history,unsigned*pending,int m,int image,int config,cudaStream_t s){
    if(!tmp||!y||!b||(vb&&!tok)||!p||!route||!ids||!experts||!count||!x||!dst||!history||!pending||
        !history->counts||!history->order||!history->prior||!history->enabled||m<4||m>8||image<=0||
        image>2147483641||unsigned(config)>=12||((uintptr_t(x)|uintptr_t(dst))&15)||
        ((uintptr_t(y)|uintptr_t(tmp)|uintptr_t(b)|uintptr_t(vb)|uintptr_t(tok)|uintptr_t(p)|uintptr_t(route)
          |uintptr_t(ids)|uintptr_t(experts)|uintptr_t(count)|uintptr_t(pending)|uintptr_t(history->counts)
          |uintptr_t(history->order)|uintptr_t(history->prior)|uintptr_t(history->enabled))&3))return -1;
    if(history->amount<0||history->amount>96||
       (history->decay!=0&&history->decay!=2&&history->decay!=3))return -3;
    if(config==0){scope546::joined<3,1,0><<<1+5,m*128,0,s>>>(tmp,y,b,vb,tok,p,route,ids,experts,count,x,dst,m,image,*history,pending);return int(cudaPeekAtLastError());}
    if(config==1){scope546::joined<3,1,1><<<1+5,m*128,0,s>>>(tmp,y,b,vb,tok,p,route,ids,experts,count,x,dst,m,image,*history,pending);return int(cudaPeekAtLastError());}
    if(config==2){scope546::joined<3,2,0><<<1+5,m*128,0,s>>>(tmp,y,b,vb,tok,p,route,ids,experts,count,x,dst,m,image,*history,pending);return int(cudaPeekAtLastError());}
    if(config==3){scope546::joined<3,2,1><<<1+5,m*128,0,s>>>(tmp,y,b,vb,tok,p,route,ids,experts,count,x,dst,m,image,*history,pending);return int(cudaPeekAtLastError());}
    if(config==4){scope546::joined<6,1,0><<<1+10,m*64,0,s>>>(tmp,y,b,vb,tok,p,route,ids,experts,count,x,dst,m,image,*history,pending);return int(cudaPeekAtLastError());}
    if(config==5){scope546::joined<6,1,1><<<1+10,m*64,0,s>>>(tmp,y,b,vb,tok,p,route,ids,experts,count,x,dst,m,image,*history,pending);return int(cudaPeekAtLastError());}
    if(config==6){scope546::joined<6,2,0><<<1+10,m*64,0,s>>>(tmp,y,b,vb,tok,p,route,ids,experts,count,x,dst,m,image,*history,pending);return int(cudaPeekAtLastError());}
    if(config==7){scope546::joined<6,2,1><<<1+10,m*64,0,s>>>(tmp,y,b,vb,tok,p,route,ids,experts,count,x,dst,m,image,*history,pending);return int(cudaPeekAtLastError());}
    if(config==8){scope546::joined<12,1,0><<<1+20,m*32,0,s>>>(tmp,y,b,vb,tok,p,route,ids,experts,count,x,dst,m,image,*history,pending);return int(cudaPeekAtLastError());}
    if(config==9){scope546::joined<12,1,1><<<1+20,m*32,0,s>>>(tmp,y,b,vb,tok,p,route,ids,experts,count,x,dst,m,image,*history,pending);return int(cudaPeekAtLastError());}
    if(config==10){scope546::joined<12,2,0><<<1+20,m*32,0,s>>>(tmp,y,b,vb,tok,p,route,ids,experts,count,x,dst,m,image,*history,pending);return int(cudaPeekAtLastError());}
    if(config==11){scope546::joined<12,2,1><<<1+20,m*32,0,s>>>(tmp,y,b,vb,tok,p,route,ids,experts,count,x,dst,m,image,*history,pending);return int(cudaPeekAtLastError());}
    return -2;
}
