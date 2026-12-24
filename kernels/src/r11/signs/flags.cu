
#include "joint.cu"
namespace joint {
__device__ __forceinline__ void release_flag(U* address,U ticket){
    asm volatile("st.release.sys.global.u64 [%1], %0;"::"l"(ticket),"l"(address):"memory");
}
__device__ __forceinline__ U poll_flag(const U* address){
    U v;asm volatile("ld.acquire.sys.global.u64 %0, [%1];":"=l"(v):"l"(address):"memory");return v;
}
__device__ __forceinline__ bool wait_flag(const U* address,U ticket,Word* fault){
    U start=clock64();
    while(poll_flag(address)!=ticket){
        if(clock64()-start>5000000000ULL){announce(fault,ticket);return false;}
        __nanosleep(64);
    }
    return true;
}
template<int N,int Style,int K>
__global__ void compact_flag(const Vec* __restrict__ x,const Vec* __restrict__ shared,Vec* __restrict__ y,
                  Region* h,unsigned* sequence,int rank,int n,int ntile,int weight,
                  int tweak,int spacing,U* times){
    int tx=threadIdx.x;
    int i=blockIdx.x;
    int t=blockDim.x;
    unsigned id=sequence[i]+1;
    U ticket=(U(id)<<32)|n;
    auto mark=[&](int j){if(times&&tx==0){U stamp;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(stamp));times[i*8+j]=stamp;}};
    int first=4*(n/4*i/ntile);
    int last=4*(n/4*(i+1)/ntile);
    int groups=(last-first)/4;
    int den=leg(N,weight,N);
    int lo=first+4*(groups*leg(rank,weight,N)/den);
    int hi=first+4*(groups*leg(rank+1,weight,N)/den);
    auto cell=[&](int step,int sender){
        auto *origin=reinterpret_cast<unsigned char*>(h->enter+step);
        return reinterpret_cast<U*>(origin+spacing*sender);
    };
    Vec *buf=(Vec*)h->inputs[rank];
    Vec *out=(Vec*)h->output;
    unsigned *ready=sequence+32;
    mark(0);
    __syncthreads();
    if(tx==0)sequence[i]=id;
    if constexpr(Style==1||Style==2){
        // The previous stripe opens this one once its stores have been issued.
        if(i>=tweak&&tx==0){
            auto start=clock64();
            while(local_get(ready+i-tweak)!=id){
                if(clock64()-start>3500000000ULL){announce(&h->fault[rank],ticket);break;}
                __nanosleep(48);
            }
        }
    }else if constexpr(Style==3){
        if(i>0)__nanosleep(tweak*i);
    }else if constexpr(Style==4){
        if(i>0&&tx==0){
            auto begin=clock64();
            while(clock64()-begin<U(tweak)*i){__nanosleep(48);}
        }
    }
    __syncthreads();
    mark(1);
    for(int j=first+tx;j<last-(hi-lo);j+=t){
        int pos=j<lo?j:j+hi-lo;
        if constexpr(K==6)buf[pos]=combine<6>(x,shared,pos);else buf[pos]=x[pos];
    }
    __syncthreads();
    mark(2);
    if constexpr(Style==1){
        if(tx==0)local_signal(ready+i,id);
    }
    if(tx==0)release_flag(cell(2*i,rank),ticket);
    if constexpr(Style==2){
        if(tx==0)local_signal(ready+i,id);
    }
    if(tx<N&&tx!=rank)wait_flag(cell(2*i,tx),ticket,&h->fault[rank]);
    __syncthreads();
    mark(3);
    for(int j=lo+tx;j<hi;j+=t){
        Vec val;
        if constexpr(K==6)val=reduce_local<N,6>(x,shared,h,rank,j);
        else val=reduce_all<N>(x,h,rank,j);
        out[j]=val;y[j]=val;
    }
    __syncthreads();
    mark(4);
    if(tx==0)release_flag(cell(2*i+1,rank),ticket);
    if(tx<N&&tx!=rank)wait_flag(cell(2*i+1,tx),ticket,&h->fault[rank]);
    __syncthreads();
    mark(5);
    for(int j=first+tx;j<last-(hi-lo);j+=t){
        int pos=j<lo?j:j+hi-lo;
        y[pos]=out[pos];
    }
    if(times){__syncthreads();mark(6);}
}
}

template<int N,int K> int signals(const Vec*x,const Vec*shared, Vec*y, Region*h, unsigned*seq,
                                 int rank,int bytes,cudaStream_t st,Plan p){
    if(bytes%10240||bytes<40960||bytes>81920||!x||!y||!seq||!h||(K==6&&!shared)||p.send<2||p.send>16||
       p.tuning<1||p.tuning>2||p.threads%32||p.threads>1024||p.threads<128||rank<0||rank>=N||p.recv<0||p.recv>16000
       ||p.algorithm<61||p.algorithm>65)return -26;
    int spacing=8<<(p.algorithm-61);
    #define LAUNCH(S) joint::compact_flag<N,S,K><<<p.send,p.threads,0,st>>>(x,shared,y,h,seq,rank,bytes/16,p.send,p.tuning,p.recv,spacing,nullptr)
    if(p.recv>16){LAUNCH(4);}
    else if(p.recv>0){LAUNCH(1);}
    else {LAUNCH(0);}
    #undef LAUNCH
    return int(cudaPeekAtLastError());
}
extern "C" int broadcast(const Vec*x,const Vec*s,Vec*y,Region*h,unsigned*q,int rank,int bytes,cudaStream_t st,Plan p,int k){
    if(p.nr==8){
        if(k==0)return signals<8,0>(x,s,y,h,q,rank,bytes,st,p);
        if(k==6)return signals<8,6>(x,s,y,h,q,rank,bytes,st,p);
    }else if(p.nr==2){
        if(k==0)return signals<2,0>(x,s,y,h,q,rank,bytes,st,p);
        if(k==6)return signals<2,6>(x,s,y,h,q,rank,bytes,st,p);
    }
    return -28;
}
