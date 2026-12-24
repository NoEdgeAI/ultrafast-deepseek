// Reproduce Guide.predict on the CPU pinned seven-vector. Inexact or
// nearly tied decisions defer to the existing numpy implementation.
#include <cmath>
#include <algorithm>
#include <limits>
extern "C" int choose12(const float* input,const double* coef,const double* cost,double rate,int cap){
    if(!input||!coef||!cost||cap<3||cap>7)return 0;
    double f[29];f[0]=1.;
    double cum=1.;
    for(int i=0;i<7;i++){
        double x=input[i];if(!std::isfinite(x)||x<0||x>1)return 0;
        double t=std::max(.002,std::min(.998,x));
        f[i+1]=x;f[i+8]=std::log(t/(1.-t));f[i+15]=x*x;
        cum*=x;f[i+22]=cum;
    }
    double a[7]={};
    for(int i=0;i<29;i++){
        for(int j=0;j<7;j++)a[j]+=f[i]*coef[7*i+j];
    }
    double best=-1e50,next=-1e50,add=0.;
    int choice=0;
    for(int j=0;j<cap;j++){
        if(!std::isfinite(a[j]))return 0;
        add+=std::max(0.,std::min(1.,a[j]));
        if(j<2)continue;
        const double val=1.+add-rate*cost[j-2];
        if(val>best){next=best;best=val;choice=j+1;}
        else next=std::max(next,val);
    }
    return best-next>1e-8?choice:0;
}
