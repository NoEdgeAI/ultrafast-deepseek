// Exact ordered router. Split K writes FP32 pieces in layout 4.
// Reduce in sequence before nonlinear transform. No rank approximation.
// The final comparison examines all 384 expert scores.
#include <cuda_runtime.h>
#include <cstdint>
#include <climits>
#include <cmath>
namespace order446 {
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
__global__ void all(const float*__restrict__ tmp,float*__restrict__ dst,
      const float*__restrict__ original,const float*__restrict__ other,
      const ID*__restrict__ input,float*__restrict__ coeff,ID*__restrict__ selected,int image){
    constexpr int T=384/Groups;
    static_assert(T%32==0);
    const int row=blockIdx.x,t=threadIdx.x,l=t&31;
    tmp+=row*6144;dst+=row*384;
    const float* b=original;
    if(other){
       const ID code0=input[row];
       if(code0>=image&&code0<image+5)b=other;
    }
    __shared__ float values[384];
    __shared__ int keys[384],picked[6];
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
template<typename ID>
int issue(const float*tmp,float*dst,const float*b,const float*other,
     const ID*input,float*coef,ID*top,int m,int img,int groups,int style,cudaStream_t st){
 #define CASE(S,G) if(style==S&&groups==G){all<G,S,ID><<<m,384/G,0,st>>>(tmp,dst,b,other,input,coef,top,img);return int(cudaPeekAtLastError());}
 #define ROW(S) CASE(S,1) CASE(S,2) CASE(S,3) CASE(S,4)
 ROW(0) ROW(1) ROW(2) ROW(3)
 #undef ROW
 #undef CASE
 return -19;
}
}
extern "C" int choose446(const float*tmp,float*dst,const float*b,const float*other,const void*input,
     float*coef,void*top,int m,int img,int bits,int groups,int style,cudaStream_t st){
 if(!tmp||!dst||!b||(other&&!input)||!coef||!top||m<4||m>8||img<=0)return -13;
 #define CALL(E) return order446::issue<E>(tmp,dst,b,other,(const E*)input,coef,(E*)top,m,img,groups,style,st)
 if(bits==32){CALL(int);}
 if(bits==64){CALL(int64_t);}
 #undef CALL
 return -14;
}
