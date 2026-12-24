// Independent stripes with ordered local dispatch. Each stripe owns distinct
// producer pages, an FP32 reduction and a consumer barrier. No relaxed
// operations on the host pages. GPU-local start tickets control pacing only.
#include "packed_ar.cu"
namespace staged {
__device__ inline void local_signal(unsigned *p,unsigned v){
    asm volatile("st.relaxed.gpu.global.u32 [%1], %0;" :: "r"(v),"l"(p):"memory");
}
__device__ inline unsigned local_get(unsigned*p){
    unsigned x;asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];":"=r"(x):"l"(p):"memory");return x;
}
template<int N,int Style>
__global__ void striped_sequence(const Vec* __restrict__ x,Vec* __restrict__ y,
                  Region* h,unsigned* sequence,int rank,int n,int ntile,int weight,
                  int tweak,U* times){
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
        buf[pos]=x[pos];
    }
    __syncthreads();
    mark(2);
    if constexpr(Style==1){
        if(tx==0)local_signal(ready+i,id);
    }
    if(tx==0)announce(&h->enter[2*i][rank],ticket);
    if constexpr(Style==2){
        if(tx==0)local_signal(ready+i,id);
    }
    if(tx<N&&tx!=rank)arrive(&h->enter[2*i][tx],ticket,&h->fault[rank]);
    __syncthreads();
    mark(3);
    for(int j=lo+tx;j<hi;j+=t){
        auto val=reduce_all<N>(x,h,rank,j);
        out[j]=val;y[j]=val;
    }
    __syncthreads();
    mark(4);
    if(tx==0)announce(&h->enter[2*i+1][rank],ticket);
    if(tx<N&&tx!=rank)arrive(&h->enter[2*i+1][tx],ticket,&h->fault[rank]);
    __syncthreads();
    mark(5);
    for(int j=first+tx;j<last-(hi-lo);j+=t){
        int pos=j<lo?j:j+hi-lo;
        y[pos]=out[pos];
    }
    if(times){__syncthreads();mark(6);}
}
}
extern "C" int advance(const void*x,void*y,void*dev,void*host,void*q,int rank,int bytes,cudaStream_t st,Plan p,U*times){
    if(p.nr!=2&&p.nr!=8)return -1;
    if(bytes<=0||bytes%512||bytes>WIDTH||rank<0||rank>=p.nr||p.send<2||p.send>16||
       p.nw!=0||p.tuning<1||p.tuning>3||p.threads<64||p.threads>1024||p.recv<=0)return -3;
    #define Q(N,S) staged::striped_sequence<N,S><<<p.send,p.threads,0,st>>>((const Vec*)x,(Vec*)y,(Region*)dev,(unsigned*)q,rank,bytes/16,p.send,p.tuning,p.recv,times)
    #define GO(S) case 40+S:if(p.nr==8){Q(8,S);}else{Q(2,S);}break;
    switch(p.algorithm){GO(0);GO(1);GO(2);GO(3);GO(4);default:return -5;}
    #undef GO
    #undef Q
    return int(cudaPeekAtLastError());
}
