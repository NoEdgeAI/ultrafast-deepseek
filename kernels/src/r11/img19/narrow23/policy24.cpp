// Small CPU-only price guide using already received preproposal features.
// Always stay at or below the number of drafts the current GPU made ready.
// No target logits, sampled ids, or client-set coefficients enter.
#include <cmath>
#include <algorithm>
#include <cstdint>
static inline int evaluate24(const float* q,const double* weights,const double* costs,double rate,int cap,int minlen){
    if(!q||!weights||!costs||!std::isfinite(rate)||rate<=0.||rate>1.||cap<1||cap>7||minlen<1||minlen>cap)return -2;
    double v[106],last=1.;v[0]=1.;
    for(int i=0;i<7;i++){
        const double x=q[i];
        if(!std::isfinite(x)||x<0.||x>1.)return -3;
        const double m=std::max(.002,std::min(.998,x));
        v[1+i]=x;v[8+i]=std::log(m/(1.-m));v[15+i]=x*x;
        last*=x;v[22+i]=last;
    }
    int k=29;
    for(int i=1;i<7;i++)for(int j=0;j<i;j++){
        v[k]=v[i+1]*v[j+1];v[k+21]=(v[i+8]*v[j+8])*.04;k++;
    }
    k+=21;
    for(double cut:{.15,.35,.55,.75,.90})for(int i=0;i<7;i++)v[k++]=std::max(0.,v[1+i]-cut);
    double z[7]={0};
    for(int j=0;j<106;j++)for(int i=0;i<7;i++)z[i]+=weights[7*j+i]*v[j];
    int best=minlen;
    double peak=-1.e30,sum=0.,prior=1.;
    for(int j=0;j<cap;j++){
        if(!std::isfinite(z[j])||!std::isfinite(costs[j])||!(costs[j]>0))return -4;
        prior=std::min(prior,std::max(0.,z[j]));
        sum+=prior;
        if(j+1<minlen)continue;
        const double candidate=sum-rate*costs[j];
        if(candidate>peak){best=j+1;peak=candidate;}
    }
    return best;
}
extern "C" int narrow24(const float* q,const double* coefficients,const double* price,double rate,int upper,int minlen){
    return evaluate24(q,coefficients,price,rate,upper,minlen);
}
extern "C" int series24(const float* x,const double* coefficients,const double* price,double rate,const int* upper,int n,int* result,int minlen){
    if(!x||!result||!upper||n<1||n>1000000)return -1;
    for(int j=0;j<n;j++){
        int i=evaluate24(x+7*j,coefficients,price,rate,upper[j],minlen);
        if(i<1)return i;
        result[j]=i;
    }
    return 0;
}
