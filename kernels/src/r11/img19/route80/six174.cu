// Exact ordered router. Split K writes FP32 pieces in layout 4.
// Reduce in sequence before nonlinear transform. No rank approximation.
// The final comparison examines all 384 expert scores.
#include <cuda_runtime.h>
#include <cstdint>
#include <climits>
#include <cmath>
namespace six174 {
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
    __shared__ int keys[384],ids[384],picked[6];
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
        if constexpr(Style==0){keys[j]=key;}
        if constexpr(Style==1){
            int w=j>>5;
            #pragma unroll
            for(int a=0;a<6;a++){
                int win=__reduce_max_sync(FULL,key);
                int ix=__ffs(__ballot_sync(FULL,win==key))-1;
                if(l==ix){
                    keys[w*6+a]=key;ids[w*6+a]=j;key=INT_MIN;
                }
            }
        }
        if constexpr(Style==2){
            int w=j>>5;
            #pragma unroll
            for(int a=0;a<6;a++){
                int win=__reduce_max_sync(FULL,key);
                int ix=__ffs(__ballot_sync(FULL,win==key))-1;
                if(l==ix){keys[a*12+w]=key;ids[a*12+w]=j;key=INT_MIN;}
            }
        }
    }
    __syncthreads();
    if(t>=32)return;
    if constexpr(Style==0){
        int list[12];
        #pragma unroll
        for(int q=0;q<12;q++)list[q]=keys[q*32+l];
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
    }else{
        int offset=(Style==1?6*l:l);
        int k=l<12?keys[offset]:INT_MIN;
        int ix=l<12?ids[offset]:384;
        #pragma unroll
        for(int a=0;a<6;a++){
            int win=__reduce_max_sync(FULL,k);
            int owner=__ffs(__ballot_sync(FULL,win==k))-1;
            int id=__shfl_sync(FULL,ix,owner);
            if(l==a)picked[a]=id;
            if(a<5&&l==owner){
              offset+=Style==1?1:12;
              k=keys[offset];ix=ids[offset];
            }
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
 ROW(0) ROW(1) ROW(2)
 #undef ROW
 #undef CASE
 return -19;
}
}
extern "C" int choose174(const float*tmp,float*dst,const float*b,const float*other,const void*input,
     float*coef,void*top,int m,int img,int bits,int groups,int style,cudaStream_t st){
 if(!tmp||!dst||!b||(other&&!input)||!coef||!top||m<4||m>8||img<=0)return -13;
 #define CALL(E) return six174::issue<E>(tmp,dst,b,other,(const E*)input,coef,(E*)top,m,img,groups,style,st)
 if(bits==32){CALL(int);}
 if(bits==64){CALL(int64_t);}
 #undef CALL
 return -14;
}
