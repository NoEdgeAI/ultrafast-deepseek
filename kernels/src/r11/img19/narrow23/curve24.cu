// Inexpensive seven-entry pricing on the same, already-exchanged rank-zero
// pre-draw features. A different budget is never allowed by a sampled token.
// Inactive calls leave the old upper bound and guide byte-for-byte untouched.
#include <cuda_runtime.h>
#include <cmath>
namespace p24 {
constexpr int F=106,N=7;
struct Prices {double delay[6];double width[5];};
__device__ __forceinline__ double feature(int i,double*v,double*l,double*p){
    if(i==0)return 1.;
    if(i<8)return v[i-1];
    if(i<15)return l[i-8];
    if(i<22){auto a=v[i-15];return __dmul_rn(a,a);}
    if(i<29)return p[i-22];
    if(i<71){
        int k=(i-29)%21;
        int a=1+(k>=1)+(k>=3)+(k>=6)+(k>=10)+(k>=15);
        int b=k-a*(a-1)/2;
        return i<50?__dmul_rn(v[a],v[b]):__dmul_rn(__dmul_rn(l[a],l[b]),.04);
    }
    int j=i-71;
    double d=(j<7?.15:j<14?.35:j<21?.55:j<28?.75:.90);
    return fmax(0.,v[j%7]-d);
}
__global__ void decision(float* shared,const double* coeff,const int* action,int* bound,const int* armed,int n,Prices cost){
    int t=threadIdx.x,b=blockIdx.x;
    int code=*action;
    if(code==0)return;
    if(code<11||code>16||b>=n)return;
    auto *x=shared+b*8;
    // An action is fixed for the whole query; only one rank supplies inputs.
    __shared__ double v[8],l[8],p[8],local[7];
    const double c=t<7?double(x[t]):0.;
    if(__syncthreads_or(!(c>=0.&&c<=1.))){if(!t)x[7]=-1.f;return;}
    if(t<7){
        v[t]=c;double w=fmin(.998,fmax(.002,c));
        l[t]=log(w/(1.-w));
    }
    __syncthreads();
    if(t<7){
        double z=1.;
        #pragma unroll
        for(int j=0;j<7;j++)if(j<=t)z=__dmul_rn(z,v[j]);
        p[t]=z;
    }
    __syncthreads();
    // Different groups work on independent positions. Only use the first
    // 106 lanes' features, reducing each row within its own warp.
    __shared__ double features[108];
    if(t<F)features[t]=feature(t,v,l,p);
    int col=t/32;
    int ix=t%32;
    __syncthreads();
    double sum=0.;
    #pragma unroll
    for(int j=0;j<4;j++){
        int k=ix+32*j;
        if(k<F)sum=__dadd_rn(sum,__dmul_rn(features[k],coeff[k*N+col]));
    }
    #pragma unroll
    for(int r=16;r>0;r>>=1)sum=__dadd_rn(sum,__shfl_down_sync(0xffffffffu,sum,r));
    if(!ix)local[col]=sum;
    __syncthreads();
    if(t<32){
        double prev=1.,cum=0.,peak=-1.e20,second=-1.e20;
        int chosen=1;
        double rate=coeff[F*N+code-11];
        double drop=cost.delay[code-11];
        #pragma unroll
        for(int j=0;j<7;j++){
            prev=fmin(prev,fmax(0.,local[j]));
            cum=__dadd_rn(cum,prev);
            double duration=j<2?cost.width[0]-drop*(2-j):cost.width[j-2];
            double value=__dsub_rn(cum,__dmul_rn(rate,duration));
            if(value>peak){second=peak;peak=value;chosen=j+1;}
            else second=fmax(second,value);
        }
        if(!t){
            if(peak-second<1.e-8){
                // A numerical tie keeps the original capped policy.
                return;
            }
            int actual=armed&&armed[b]?max(chosen,3):7;
            if(armed&&armed[b])bound[b]=actual;
            // Results remain small exactly-representable FP32 integers.
            x[7]=float(2048+code*100+actual*10+chosen);
        }
    }
}
}
extern "C" int dispatch24(float*x,const double*weights,const int*action,int*limit,const int*armed,int n,cudaStream_t st){
    if(!x||!weights||!action||!limit||!armed||n<1||n>500000)return -1;
    p24::Prices table{{.30,.45,.60,.75,.90,1.05},{8.483684,8.929495,9.448351,10.239172,10.900448}};
    p24::decision<<<n,224,0,st>>>(x,weights,action,limit,armed,n,table);
    return int(cudaPeekAtLastError());
}
