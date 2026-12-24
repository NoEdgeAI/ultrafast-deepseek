// Low-latency CPU fallback benchmark. Reuses the existing system-scope
// tickets. Each stripe has independent sends, FP32 sums and reads.
#include "joint.cu"
namespace cpu14{
template<int K,bool WARP>
__global__ void parts(const Vec* __restrict__ x,const Vec* __restrict__ s,Vec* __restrict__ y,
                      Region*h,unsigned*sequence,int rank,int bytes,int nw,int gap){
    int t=threadIdx.x,i=blockIdx.x,nt=blockDim.x,count=gridDim.x;
    unsigned id=sequence[i]+1;
    unsigned*ready=sequence+32;
    U ticket=U(id)<<32|unsigned(bytes);
    int first=4*((bytes/64)*i/count), last=4*((bytes/64)*(i+1)/count);
    int workers=nw/count;
    Vec*dst=reinterpret_cast<Vec*>(h->inputs[rank]);
    const Vec*source=reinterpret_cast<const Vec*>(h->output);
    __syncthreads();
    if(!t){
        sequence[i]=id;
        if(gap>16&&i>0){
            auto start=clock64();while(clock64()-start<U(gap)*i)__nanosleep(48);
        }else if(gap>0&&gap<=16&&i>=gap){
            auto start=clock64();
            while(staged::local_get(ready+i-gap)!=id){
                if(clock64()-start>3500000000ULL){announce(&h->fault[rank],ticket);break;}
                __nanosleep(48);
            }
        }
    }
    __syncthreads();
    for(int j=first+t;j<last;j+=nt){
        if constexpr(K==6)dst[j]=joint::combine<6>(x,s,j);
        else dst[j]=x[j];
    }
    __syncthreads();
    if(!t){
        if(gap>0&&gap<=16)staged::local_signal(ready+i,id);
        announce(&h->enter[i][rank],ticket);
    }
    if constexpr(WARP){
        // Each warp waits just once on the CPU worker who owns its subrange.
        for(int k=t/32;k<workers;k+=nt/32){
            int w=i*workers+k;
            if((t&31)==0)arrive(h->exit+w,ticket,h->fault+rank);
            __syncwarp();
            int a=4*((bytes/64)*w/nw),b=4*((bytes/64)*(w+1)/nw);
            for(int j=a+(t&31);j<b;j+=32)y[j]=source[j];
        }
    }else{
        if(t<workers)arrive(h->exit+i*workers+t,ticket,h->fault+rank);
        __syncthreads();
        for(int j=first+t;j<last;j+=nt)y[j]=source[j];
    }
}
}
extern "C" int transfer14(const Vec*x,const Vec*s,Vec*y,Region*h,unsigned*q,int rank,int bytes,cudaStream_t st,Plan p,int k){
    if((p.nr!=8&&p.nr!=2)||!x||!y||!h||!q||p.nw>32||p.nw<4||bytes%10240||bytes<40960||bytes>81920||
       rank<0||rank>=p.nr||p.send<1||p.send>16||p.nw%p.send||p.threads<64||p.threads>1024||p.threads%32||
       p.recv<0||p.recv>16000||p.algorithm<71||p.algorithm>72||(k==6&&!s))return -35;
    #define SEND(K,H) cpu14::parts<K,H><<<p.send,p.threads,0,st>>>(x,s,y,h,q,rank,bytes,p.nw,p.recv)
    if(k==0){if(p.algorithm==71){SEND(0,false);}else{SEND(0,true);}}
    else if(k==6){if(p.algorithm==71){SEND(6,false);}else{SEND(6,true);}}
    else return -38;
    #undef SEND
    return int(cudaPeekAtLastError());
}
