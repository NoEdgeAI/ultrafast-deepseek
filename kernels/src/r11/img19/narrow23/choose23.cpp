// Price only requests that the old pre-draw rule would already cap at
// three guesses. Eight original shards, same confidence projection and
// unaltered long-width policy. No access to samples or future token IDs.
#include <cmath>
#include <algorithm>
extern "C" int reduce23(const float *q,const double *w,const double *cost,double rate,int cap,int min_draft){
    if(!q||!w||!cost||rate<=0.||rate>1.||cap<3||cap>7||min_draft<1||min_draft>2)return -1;
    double f[29];f[0]=1.;
    double product=1.;
    for(int j=0;j<7;j++){
        double x=q[j];if(!std::isfinite(x)||x<0.||x>1.)return 3;
        double a=std::min(.998,std::max(.002,x));
        f[1+j]=x;
        f[8+j]=std::log(a/(1.-a));
        f[15+j]=x*x;
        product*=x;
        f[22+j]=product;
    }
    double tested[7]={};
    for(int j=0;j<29;j++)for(int i=0;i<7;i++)tested[i]+=f[j]*w[7*j+i];
    double top=-1.e30,runner=-1.e30,n=0.;
    int best=3;
    for(int j=0;j<cap;j++){
        if(!std::isfinite(tested[j])||cost[j]<=0.||!std::isfinite(cost[j]))return -1;
        n+=std::min(1.,std::max(0.,tested[j]));
        if(j+1<min_draft)continue;
        double margin=n-rate*cost[j];
        if(margin>top){runner=top;top=margin;best=j+1;}
        else runner=std::max(margin,runner);
    }
    return (top-runner>1.e-8)?std::min(best,3):3;
}
