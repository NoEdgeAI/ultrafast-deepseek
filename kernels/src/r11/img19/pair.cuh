#include "extended.cuh"
#include "read18.cuh"
#include "predict.cuh"
#include <dlfcn.h>
#include <map>

namespace cost18 {
using U=unsigned char;
using G=int(*)(const void*,const void*,const void*,void*,void*,int*,const int*,const int*,const int*,const float*,int,int,int,int,int,cudaStream_t);
using I=int(*)(const int*,int*,int*,int*,const void*,void*,int,int,cudaStream_t);
using I18=int(*)(const int*,int*,int*,int*,const void*,void*,int,int,cudaStream_t,const RouteBook18*);
using AR=int(*)(const void*,const void*,void*,void*,unsigned*,int,int,cudaStream_t,Plan,int,const WarmList*,int,int,const int*,const ReadBook18*);
AR forecast=nullptr;
I18 prep18=nullptr;
I prepare=nullptr;
G mul=nullptr;
constexpr int U1=1638400,D1=819200,S1=102400,S2=51200,N=384;
constexpr int OUT=48*5120;
struct Trial {
  int layer,step;
  int source[48],popular[8],next[8];
};
static_assert(sizeof(Trial)==264);
struct Heap {
  U *up,*dn,*a,*b;
  bf *act,*bridge,*hidden,*result;
  int *slots,*experts,*num,*locks,*seen,*ranked,*prior,*flags;
  float *partial,*weight;
  Trial *events;
};
Heap g[8];
Trial sample[MAXB];
int count=0,down=0,decay=2,amount=3;
bool with_moe=true;
int test=0,phase=0;
std::map<std::pair<int,int>,std::vector<bf>> verify;
void bind(){
    auto a=dlopen("../../engine/decode/libshort.so",RTLD_NOW|RTLD_LOCAL);
    auto b=dlopen("./librecent.so",RTLD_NOW|RTLD_LOCAL);
    if(!a||!b){fprintf(stderr,"dynamic link error %s\n",dlerror());exit(18);}
    prepare=reinterpret_cast<I>(dlsym(a,"init8"));
    mul=reinterpret_cast<G>(dlsym(a,"gemm"));
    prep18=reinterpret_cast<I18>(dlsym(b,"recent18"));
    forecast=reinterpret_cast<AR>(dlsym(b,"anticipate18"));
    assert(prepare&&mul&&prep18&&forecast);
    for(int i=0;i<nr;i++){
        CUDA(cudaSetDevice(i));auto& r=g[i];
        size_t free,total;CUDA(cudaMemGetInfo(&free,&total));
        if(free<4ULL*1024*1024*1024){fprintf(stderr,"reserved device %d\n",i);exit(2);}
        CUDA(cudaMalloc(&r.up,U1*N));CUDA(cudaMalloc(&r.dn,D1*N));
        CUDA(cudaMalloc(&r.a,S1*N));CUDA(cudaMalloc(&r.b,S2*N));
        CUDA(cudaMalloc(&r.act,2*8*5120));CUDA(cudaMalloc(&r.bridge,2*48*640));
        CUDA(cudaMalloc(&r.hidden,2*48*320));CUDA(cudaMalloc(&r.result,2*OUT*MAXB));
        CUDA(cudaMalloc(&r.slots,4*384));CUDA(cudaMalloc(&r.experts,4*48));CUDA(cudaMalloc(&r.num,4));
        CUDA(cudaMalloc(&r.locks,512*4));CUDA(cudaMalloc(&r.seen,MAXB*384*4));
        CUDA(cudaMalloc(&r.ranked,MAXB*8*4));CUDA(cudaMalloc(&r.prior,MAXB*384*4));CUDA(cudaMalloc(&r.flags,4));
        CUDA(cudaMalloc(&r.weight,4*48));CUDA(cudaMalloc(&r.partial,8*1024*1024));CUDA(cudaMalloc(&r.events,sizeof(Trial)*MAXB));
        fill16<<<8192,256,0,st[i]>>>((unsigned*)r.up,(U1*N)/4,34173+37*i);
        fill16<<<8192,256,0,st[i]>>>((unsigned*)r.dn,(D1*N)/4,193+13*i);
        CUDA(cudaMemsetAsync(r.a,117,S1*N,st[i]));CUDA(cudaMemsetAsync(r.b,118,S2*N,st[i]));
        CUDA(cudaMemsetAsync(r.locks,0,4*512,st[i]));CUDA(cudaMemsetAsync(r.seen,0,MAXB*384*4,st[i]));
        CUDA(cudaMemsetAsync(r.weight,0,48*4,st[i]));CUDA(cudaStreamSynchronize(st[i]));
    }
}
// Use per-step read-only indices computed strictly from earlier frames;
// the actual update and reordering run every iteration into a separate
// buffer, so replaying a graph cannot learn from its own current route.
void fixture(const char* path,int m,int trial){
    FILE*f=fopen(path,"rb");assert(f);
    assert(fseek(f,(long)sizeof(Trial)*batch*(5*trial+m-4),SEEK_SET)==0);
    assert(int(fread(sample,sizeof(Trial),batch,f))==batch);
    fclose(f);std::vector<int>w(MAXB*384);
    for(int j=0;j<batch;j++){
        auto&t=sample[j];
        assert(t.layer>=0&&t.layer<40&&t.step>0);
        for(int e:t.popular)assert(unsigned(e)<384);
        for(int e:t.next)assert(unsigned(e)<384);
        for(int k=0;k<m*6;k++)assert(unsigned(t.source[k])<384);
        for(int k=0;k<6;k++)w[j*384+t.popular[k]]=8*(6-k);
    }
    for(int i=0;i<nr;i++){
        CUDA(cudaSetDevice(i));auto& r=g[i];
        CUDA(cudaMemcpy(r.prior,w.data(),w.size()*sizeof(int),cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(r.events,sample,batch*sizeof(Trial),cudaMemcpyHostToDevice));
    }
    verify.clear();references.clear();
}
void set(int i){
    cudaStream_t stream=st[i];auto& r=g[i];
    CUDA(cudaMemsetAsync(r.flags,count>0?(test==8?1:test):0,4,stream));
    CUDA(cudaMemsetAsync(r.result,0,2*OUT*batch,stream));
    CUDA(cudaMemsetAsync(r.seen,0,MAXB*384*4,stream));
}
WarmList request(int i,int j,int rows){
    const auto& d=devices[i];auto& r=g[i];
    auto base=d.w+j*SLOT;auto v=base+PROJA+PROJB;
    WarmList q={};
    auto span=[&](const U*a,int n){q.span[q.count++]={a,n,0};};
    span(base,GATE);span(base+GATE,UP);span(base+GATE+UP,DN);span(v,UP/32);span(v+UP/32,DN/32);
    q.unused=rows==4?2:3;
    for(int t=0;t<q.unused;t++)span(r.up+sample[j].popular[t]*U1,U1);
    return q;
}
void reduce(int i,int j,const bf* a,bf* b,int size,Plan plan){
    auto& r=g[i];
    WarmList w=request(i,j,size/10240);
    if(count<0){
       CUDA(anticipate16b(a,nullptr,b,shared_,seq[i],i,size,st[i],plan,0,&w,7,64,(const int*)(seq[i]+80)));
    }else{
       ReadBook18 hints{r.up,r.dn,r.events[j].next,r.flags,max(1,count),down};
       CUDA(forecast(a,nullptr,b,shared_,seq[i],i,size,st[i],plan,0,&w,7,blocks,(const int*)(seq[i]+80),&hints));
    }
}
// Fixed synthetic activation for the paired timing, identical for all arms.
// Uses the real W13 + W2 projections but no claim of equivalence to complete
// MoE nonlinearities. The separate replay runs the installed activation.
__global__ void activate(const bf*x,bf*y,int n){
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    if(i<n){
        int j=i/320*640+i%320;
        float a=fminf(10.f,__bfloat162float(x[j])),b=fminf(10.f,fmaxf(-10.f,__bfloat162float(x[j+320])));
        y[i]=__float2bfloat16_rn(.16f*a*b/(1.f+__expf(-a)));
    }
}
void step(int i,int j,bf*b,int m){
    if(!with_moe)return;
    auto& r=g[i];auto stream=st[i];
    if(count<0){
       CUDA(prepare(r.events[j].source,r.slots,r.experts,r.num,b,r.act,m,256,stream));
    }else{
       RouteBook18 book={r.seen+j*384,r.ranked+j*8,r.prior+j*384,r.flags,decay,amount};
       CUDA(prep18(r.events[j].source,r.slots,r.experts,r.num,b,r.act,m,256,stream,&book));
    }
    CUDA(mul(r.act,r.up,r.a,r.bridge,r.partial,r.locks,r.slots,r.experts,r.num,r.weight,m,640,5120,6,5,stream));
    activate<<<(m*6*320+255)/256,256,0,stream>>>(r.bridge,r.hidden,m*6*320);
    CUDA(mul(r.hidden,r.dn,r.b,r.result+j*OUT,r.partial,r.locks,r.slots,r.experts,r.num,r.weight,m*6,5120,320,1,1,stream));
}
void check(int i,int m){
    if(!with_moe)return;
    std::vector<bf> ans(batch*OUT);
    CUDA(cudaSetDevice(i));CUDA(cudaMemcpy(ans.data(),g[i].result,ans.size()*2,cudaMemcpyDeviceToHost));
    auto& prev=verify[std::make_pair(i,m)];
    if(prev.empty()){
        assert(reader==0);
        size_t nonzero=0;
        for(auto a:ans){assert(std::isfinite(__bfloat162float(a)));if(float(a)!=0.f)nonzero++;}
        if(nonzero<size_t(batch*m*5120)){fprintf(stderr,"degenerate activation\n");exit(22);}
        prev=ans;
    }else if(memcmp(prev.data(),ans.data(),ans.size()*2)){fprintf(stderr,"projection mismatch for rank %d m%d\n",i,m);exit(21);}
}
}
