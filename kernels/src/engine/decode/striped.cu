// One CUDA graph entry per phase, with no host synchronizations.
// Rank-local stream order releases the producer pages before signalling.
// A single CTA waits for the input and publishes its reduction. Every
// reducer finishes reading before any rank can send the following frame.
#include "fabric.cu"
namespace stripes {
template<bool In,bool Full>
__global__ void transfer(const Vec* __restrict__ src, Vec* __restrict__ dst, int lo, int hi, int n) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    int stride=blockDim.x*gridDim.x;
    if constexpr(Full){
        for(int a=t;a<n;a+=stride)dst[a]=src[a];
    }else{
        for(int a=t;a<n-(hi-lo);a+=stride){
            int j=a<lo?a:a+hi-lo;
            dst[j]=src[j];
        }
    }
}
template<bool Phase,bool Trace,int N>
__global__ void gate(Region* h,unsigned *seq,int r,int n,U* times){
    unsigned t=threadIdx.x;
    auto g=seq[0]+unsigned(!Phase);
    U ticket=(U(g)<<32)|n;
    __syncthreads();
    if(t==0){
        if constexpr(!Phase)seq[0]=g;
        announce(&h->enter[int(Phase)][r],ticket);
    }
    if(t<N&&t!=r)arrive(&h->enter[int(Phase)][t],ticket,&h->fault[r]);
    if constexpr(Trace){
        __syncthreads();
        if(!t){U v;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(v));times[Phase?4:2]=v;}
    }
}
template<int N,bool Split>
__global__ void part(const Vec* __restrict__ x,Vec* __restrict__ y,Region* h,int r,int lo,int hi){
    Vec *copy=(Vec*)h->output;
    int i=lo+blockDim.x*blockIdx.x+threadIdx.x;
    for(;i<hi;i+=blockDim.x*gridDim.x){
        auto v=reduce_all<N>(x,h,r,i);copy[i]=v;
        if constexpr(Split)y[i]=v;
    }
}
template<int N,bool Trace,bool Combined>
__global__ void bridge(const Vec* __restrict__ x,Vec* __restrict__ y,Region* h,
        unsigned *seq,int r,int lo,int hi,int n,U* times,int tag){
    int t=threadIdx.x;
    auto step=seq[0]+1;
    U ticket=(U(step)<<32)|n;
    auto stamp=[&](int pos){
        if constexpr(Trace){if(t==0){U v;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(v));times[pos]=v;}}
    };
    stamp(1);
    __syncthreads();
    if(t==0){seq[0]=step;announce(&h->enter[0][r],ticket);}
    if(t<N&&t!=r)arrive(&h->enter[0][t],ticket,&h->fault[r]);
    __syncthreads();
    stamp(2);
    Vec *out=(Vec*)h->output;
    for(int i=lo+t;i<hi;i+=blockDim.x){
        auto v=reduce_all<N>(x,h,r,i);out[i]=v;y[i]=v;
    }
    __syncthreads();
    stamp(3);
    if(t==0)announce(&h->enter[1][r],ticket);
    if(t<N&&t!=r)arrive(&h->enter[1][t],ticket,&h->fault[r]);
    __syncthreads();
    stamp(4);
    if constexpr(Combined){
        for(int a=t;a<n-(hi-lo);a+=blockDim.x){
            int i=a<lo?a:a+hi-lo;y[i]=out[i];
        }
    }
    if constexpr(Trace){__syncthreads();stamp(5);}
}
template<int N,bool Trace>
int launch(const Vec* x,Vec* y,Region* s,Region* host,unsigned* q,int r,int bytes,cudaStream_t st,Plan p,U* time){
    int n=bytes/16;
    int eq=N==8?6+p.tuning*2:2;
    auto w=[&](int a){return 4*(n/4*(N==8?a+(a>0?p.tuning-1:0)+(a>6?p.tuning-1:0):a)/eq);};
    int lo=w(r),hi=w(r+1);
    if constexpr(Trace)ar7::tag<<<1,1,0,st>>>(time);
    Vec *tx=(Vec*)s->inputs[r];
    if(!p.send){
        CAPTURE_CHECK(cudaMemcpyAsync(host->inputs[r],x,bytes,cudaMemcpyDeviceToHost,st));
    }else if(p.algorithm==20){
        transfer<true,true><<<p.send,256,0,st>>>(x,tx,lo,hi,n);
    }else{
        transfer<true,false><<<p.send,256,0,st>>>(x,tx,lo,hi,n);
    }
    if(p.algorithm==20){
        ar7::cpu_ready<Trace,true><<<1,64,0,st>>>(s,q,r,bytes,p.nw,time);
    }else if(p.algorithm==21){
        bridge<N,Trace,false><<<1,p.threads,0,st>>>(x,y,s,q,r,lo,hi,n,time,0);
    }else if(p.algorithm==22){
        bridge<N,Trace,true><<<1,p.threads,0,st>>>(x,y,s,q,r,lo,hi,n,time,0);
        if constexpr(Trace)ar7::tag<<<1,1,0,st>>>(time+6);
        return int(cudaPeekAtLastError());
    }else if(p.algorithm==23){
        if constexpr(Trace)ar7::tag<<<1,1,0,st>>>(time+1);
        gate<false,Trace,N><<<1,32,0,st>>>(s,q,r,n,time);
        part<N,true><<<p.threads/128,128,0,st>>>(x,y,s,r,lo,hi);
        if constexpr(Trace)ar7::tag<<<1,1,0,st>>>(time+3);
        gate<true,Trace,N><<<1,32,0,st>>>(s,q,r,n,time);
        if constexpr(Trace)ar7::tag<<<1,1,0,st>>>(time+5);
    }else return -4;
    if(p.algorithm==20)transfer<false,true><<<p.recv,256,0,st>>>((Vec*)s->output,y,lo,hi,n);
    else transfer<false,false><<<p.recv,256,0,st>>>((Vec*)s->output,y,lo,hi,n);
    if constexpr(Trace)ar7::tag<<<1,1,0,st>>>(time+6);
    return int(cudaPeekAtLastError());
}
}
extern "C" int striped(const void*x,void*y,void*dev,void*host,void*q,int rank,int bytes,cudaStream_t st,Plan p,U*time){
    if(p.nr!=2&&p.nr!=8)return -1;
    if(bytes<=0||bytes%64||bytes>WIDTH||rank<0||rank>=p.nr||p.send<0||p.send>96||p.recv>96||p.recv<1||
       p.nw<0||p.nw>MT||p.tuning<1||p.tuning>3||p.threads>1024||p.threads<128)return -3;
    #define STRIPES(N,T) stripes::launch<N,T>((const Vec*)x,(Vec*)y,(Region*)dev,(Region*)host,(unsigned*)q,rank,bytes,st,p,time)
    if(time)return p.nr==8?STRIPES(8,true):STRIPES(2,true);
    return p.nr==8?STRIPES(8,false):STRIPES(2,false);
    #undef STRIPES
}
