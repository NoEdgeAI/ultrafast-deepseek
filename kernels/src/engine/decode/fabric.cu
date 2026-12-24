// Variants of the 40-80KiB allreduce on eight non-P2P PCIe devices.
// All operations are synchronous within one graph stream per rank.
// Two producer barriers protect both host buffers even for mixed sizes.
#include "wave.cu"
#include <vector>
#include <algorithm>
#define CAPTURE_CHECK(cmd) do{auto cuda_rc_=(cmd); if(cuda_rc_!=cudaSuccess)return int(cuda_rc_);}while(0)
namespace ar7 {
template<int N, bool Trace, bool DMA, bool Local>
__global__ void merge(const Vec* __restrict__ source, Vec* __restrict__ out, Region* s,
                     unsigned* seq, int rank, int n, int extra, U* time, int tune){
    int t=threadIdx.x;
    int b=blockIdx.x;
    int units=gridDim.x;
    int first=(n/4*b/units)*4;
    int last=(n/4*(b+1)/units)*4;
    int span=last-first;
    int total=(N==8)?6+2*extra:2;
    int lo=first+4*((span/4)*leg(rank,extra,N)/total);
    int hi=first+4*((span/4)*leg(rank+1,extra,N)/total);
    unsigned cur=seq[b]+1;
    U ticket=(U(cur)<<32)|n;
    auto stamp=[&](int i){
        if constexpr(Trace){if(t==0){U v;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(v));time[i]=v;}}
    };
    stamp(1);
    __syncthreads();
    if(t==0){
        seq[b]=cur;
        announce(&s->enter[2*b][rank],ticket);
    }
    if(t<N&&t!=rank)arrive(&s->enter[2*b][t],ticket,&s->fault[rank]);
    __syncthreads();
    stamp(2);
    Vec* z=(Vec*)s->output;
    for(int pos=lo+t;pos<hi;pos+=blockDim.x){
        Vec y=reduce_all<N>(source,s,rank,pos);
        z[pos]=y;
        if constexpr(!DMA)out[pos]=y;
    }
    __syncthreads();
    stamp(3);
    if(t==0)announce(&s->enter[2*b+1][rank],ticket);
    if(t<N&&t!=rank)arrive(&s->enter[2*b+1][t],ticket,&s->fault[rank]);
    __syncthreads();
    stamp(4);
    if constexpr(!DMA){
        if constexpr(Local){
            // Split readback at the locally committed interval.
            for(int i=first+t;i<lo;i+=blockDim.x)out[i]=z[i];
            for(int i=hi+t;i<last;i+=blockDim.x)out[i]=z[i];
        }else{
            for(int i=first+t;i<last-(hi-lo);i+=blockDim.x){
                int j=i>=lo?i+hi-lo:i;out[j]=z[j];
            }
        }
    }
    if constexpr(Trace){__syncthreads();stamp(5);}
}
template<bool Trace,bool WaitAll>
__global__ void cpu_ready(Region* s,unsigned* seq,int rank,int bytes,int workers,U *times){
    unsigned t=threadIdx.x;
    unsigned id=seq[0]+1;
    U state=U(id)<<32|bytes;
    U v;
    if constexpr(Trace){if(!t){asm volatile("mov.u64 %0, %%globaltimer;":"=l"(v));times[1]=v;}}
    __syncthreads();
    if(!t){seq[0]=id;announce(&s->enter[0][rank],state);}
    if constexpr(WaitAll){
        if(t<workers)arrive(&s->exit[t],state,&s->fault[rank]);
    }else{
        if(!t)arrive(&s->exit[MT-1],state,&s->fault[rank]);
    }
    __syncthreads();
    if constexpr(Trace){if(!t){asm volatile("mov.u64 %0, %%globaltimer;":"=l"(v));times[2]=times[3]=times[4]=times[5]=v;}}
}
__global__ void tag(U *time){
    U v;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(v));time[0]=v;
}
template<bool Trace,int N>
int run(const Vec *x,Vec *y,Region *s,Region *h,unsigned* seq,int rank,int bytes,cudaStream_t sm,Plan p,U *trace){
    if constexpr(Trace)tag<<<1,1,0,sm>>>(trace);
    CAPTURE_CHECK(cudaMemcpyAsync(h->inputs[rank],x,bytes,cudaMemcpyDeviceToHost,sm));
    if(p.algorithm==10){
        cpu_ready<Trace,true><<<1,64,0,sm>>>(s,seq,rank,bytes,p.nw,trace);
    }else if(p.algorithm==11){
        merge<N,Trace,true,false><<<p.recv,p.threads,0,sm>>>(x,y,s,seq,rank,bytes/16,p.tuning,trace,0);
    }else if(p.algorithm==12){
        merge<N,Trace,false,false><<<p.recv,p.threads,0,sm>>>(x,y,s,seq,rank,bytes/16,p.tuning,trace,0);
    }else if(p.algorithm==13){
        merge<N,Trace,false,true><<<p.recv,p.threads,0,sm>>>(x,y,s,seq,rank,bytes/16,p.tuning,trace,0);
    }else return -4;
    CAPTURE_CHECK(cudaPeekAtLastError());
    if(p.algorithm<12)CAPTURE_CHECK(cudaMemcpyAsync(y,h->output,bytes,cudaMemcpyHostToDevice,sm));
    if constexpr(Trace)tag<<<1,1,0,sm>>>(trace+6);
    return int(cudaPeekAtLastError());
}
}
extern "C" int fabric(const void*x,void*y,void*d,void*h,void*q,int rank,int bytes,cudaStream_t s,Plan p,U* time){
    if(p.nr!=2&&p.nr!=8)return -1;
    if(bytes<=0||bytes%64||bytes>WIDTH||rank<0||rank>=p.nr||p.send!=0||p.recv>8||p.recv<1||
       p.nw<0||p.nw>MT||p.tuning<1||p.tuning>3||p.threads>1024||p.threads<32||(time&&p.recv!=1))return -3;
    #define R(A,N) ar7::run<A,N>((const Vec*)x,(Vec*)y,(Region*)d,(Region*)h,(unsigned*)q,rank,bytes,s,p,time)
    if(time)return p.nr==8?R(true,8):R(true,2);
    return p.nr==8?R(false,8):R(false,2);
    #undef R
}
