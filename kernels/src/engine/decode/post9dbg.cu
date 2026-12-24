#include "post9.cu"
// Break apart the exact dependency at each BF16 rounding site.
template<int Use>
__global__ void broken(const bf* __restrict__ x,const bf* __restrict__ r,
             const float* __restrict__ pm,const float* __restrict__ cm,
             const float* __restrict__ pre,bf* __restrict__ y,bf* __restrict__ u) {
    int row=blockIdx.y,t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=5120)return;
    float v=0.f;
    #pragma unroll
    for(int j=0;j<4;j++){
        float s=pm[4*row+j]*f(x[row*H+t]);
        #pragma unroll
        for(int k=0;k<4;k++){
            float a=f(r[(row*4+k)*H+t])*cm[16*row+4*k+j];
            if constexpr(Use&1)s=__fadd_rn(a,s);
            else s=__fmaf_rn(f(r[(row*4+k)*H+t]),cm[16*row+4*k+j],s);
        }
        auto p=b(s);
        y[(row*4+j)*H+t]=p;
        if constexpr(Use&2)v=__fadd_rn(__fmul_rn(pre[4*row+j],f(p)),v);
        else v=__fmaf_rn(pre[4*row+j],f(p),v);
    }
    u[row*H+t]=b(v);
}
extern "C" int split_probe(const bf*x,const bf*r,const float*pm,const float*cm,const float*pre,bf*y,bf*out,int n,int style,cudaStream_t st){
    if(n<=0||n>8)return -1;
    #define LAUNCH_SPLIT(X) case X:broken<X><<<dim3(20,n),256,0,st>>>(x,r,pm,cm,pre,y,out);break
    switch(style){LAUNCH_SPLIT(0);LAUNCH_SPLIT(1);LAUNCH_SPLIT(2);LAUNCH_SPLIT(3);default:return -2;}
    return int(cudaPeekAtLastError());
}
