// Calculate a conservative upper bound on the selected K for the existing
// marginal price. Near ties, invalid inputs and inactive requests retain
// the full draft. The two cost tables are still owned by the original guide.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
__global__ void choose_gpu(float*shared,const double*coef,const double*cost,
                           const int*armed,int*gate,int rows){
    int t=threadIdx.x,i=blockIdx.x;
    float*x=shared+8*i;
    if(!armed[i]){
        if(!t){gate[i]=7;x[7]=7;}
        return;
    }
    double a=t<7?double(x[t]):0.;
    if(__any_sync(0xffffffff,!(a>=0.&&a<=1.))){
        if(!t){gate[i]=7;x[7]=7;}
        return;
    }
    double w=fmin(.998,fmax(.002,a));
    double logit=log(w/(1.-w));
    double work=0.;
    // One product per lane. Fetch coefficients with aligned warp reads.
    double A[29];
    #pragma unroll
    for(int j=0;j<29;j++)A[j]=coef[j*7+(t%7)];
    double c=1.;
    work=A[0];
    #pragma unroll
    for(int j=0;j<7;j++){
        double v=__shfl_sync(0xffffffff,a,j);
        work=__dadd_rn(work,__dmul_rn(v,A[j+1]));
    }
    #pragma unroll
    for(int j=0;j<7;j++){
        double v=__shfl_sync(0xffffffff,logit,j);
        work=__dadd_rn(work,__dmul_rn(v,A[j+8]));
    }
    #pragma unroll
    for(int j=0;j<7;j++){
        double v=__shfl_sync(0xffffffff,a,j);
        work=__dadd_rn(work,__dmul_rn(__dmul_rn(v,v),A[j+15]));
    }
    #pragma unroll
    for(int j=0;j<7;j++){
        c=__dmul_rn(c,__shfl_sync(0xffffffff,a,j));
        work=__dadd_rn(work,__dmul_rn(c,A[j+22]));
    }
    double z=fmin(1.,fmax(0.,work));
    double sum=0.,best=-1.e40,second=-1.e40;
    int k=7;
    #pragma unroll
    for(int j=0;j<7;j++){
        sum=__dadd_rn(sum,__shfl_sync(0xffffffff,z,j));
        if(j<2)continue;
        double val=__dsub_rn(__dadd_rn(1.,sum),__dmul_rn(.35,cost[j-2]));
        if(val>best){second=best;best=val;k=j+1;}
        else second=fmax(second,val);
    }
    if(t==0){
        // A prefix-restricted argmax can increase neither the selected
        // index nor the maximum score. Keep all 7 for numerical near ties.
        if(best-second<1.e-6||!isfinite(best))k=7;
        gate[i]=k;x[7]=float(k);
    }
}
extern "C" int ceiling(float*shared,const double*coef,const double*cost,const int*armed,int*gate,int rows,cudaStream_t st){
    if(!shared||!coef||!cost||!armed||!gate||rows<=0||rows>1000000)return -51;
    choose_gpu<<<rows,32,0,st>>>(shared,coef,cost,armed,gate,rows);
    return int(cudaPeekAtLastError());
}
