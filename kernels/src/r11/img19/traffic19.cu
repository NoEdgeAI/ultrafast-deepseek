#include "joint.cu"
#include "read18.cuh"
namespace joint {
template<int N,int Style,int K>
__global__ void history_sequence18(const Vec* __restrict__ x,const Vec* __restrict__ shared,Vec* __restrict__ y,
                  Region* h,unsigned* sequence,int rank,int n,int ntile,int weight,
                  int tweak,U* times,WarmList weights,int mode,const int* active,ReadBook18 books){
    if(blockIdx.x>=ntile){
        if(active&&!((*active)&(K==6?2:1)))return;
        unsigned policy=unsigned(*books.enabled);
        if(policy&&((*active)&4)){
            ReadBook18 local=books;
            // The predictor always produces five in-range expert indices.
            // Only immutable extra L2 reads are changed, never routing.
            if((policy&255u)==2u) {local.count=5;local.down=5;}
            else if((policy&255u)==3u) {local.count=3;local.down=3;}
            else if((policy&255u)==4u) {local.count=5;local.down=0;}
            else if((policy&255u)==5u) {local.count=0;local.down=0;}
            history_read(weights,blockIdx.x-ntile,gridDim.x-ntile,local);
        }
        else warm16(weights,mode,blockIdx.x-ntile,gridDim.x-ntile,((*active)&4));
        return;
    }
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
        if constexpr(K==0)buf[pos]=x[pos];else buf[pos]=combine<K>(x,shared,pos);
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
        Vec val;
        if constexpr(K==0)val=reduce_all<N>(x,h,rank,j);
        else val=reduce_local<N,K>(x,shared,h,rank,j);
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

template<int K> static int warmcall(const Vec*x,const Vec*s,Vec*y,Region*dev,unsigned*q,
                       int r,int bytes,cudaStream_t stream,Plan p,const WarmList& a,int mode,int blocks,const int* active,const ReadBook18& books){
    #define FIRE(N,S) joint::history_sequence18<N,S,K><<<p.send+blocks,p.threads,0,stream>>>(x,s,y,dev,q,r,bytes/16,p.send,p.tuning,p.recv,nullptr,a,mode,active,books)
    if(p.algorithm==44){if(p.nr==8){FIRE(8,4);}else{FIRE(2,4);}}
    else if(p.algorithm==41){if(p.nr==8){FIRE(8,1);}else{FIRE(2,1);}}
    else return -3;
    #undef FIRE
    return int(cudaPeekAtLastError());
}
extern "C" int anticipate18(const Vec*x,const Vec*s,Vec*y,Region*h,unsigned*q,int r,int bytes,cudaStream_t st,Plan p,int k,const WarmList*a,int mode,int blocks,const int*active,const ReadBook18*books){
    if(!x||!y||!h||!q||!a||!admissible(*a)||blocks<0||blocks>2048||mode<1||mode>7)return -30;
    if(bytes<40960||bytes>81920||bytes%10240||p.nw||r<0||r>=p.nr||(p.nr!=8&&p.nr!=2))return -31;
    if(p.send<2||p.send>8||p.threads!=256||p.tuning<1||p.tuning>2||p.recv<1||p.recv>8100)return -32;
    if(k!=0||!active||mode!=7||!books||!valid18(*books)||a->count-a->unused!=5)return -34;
    if(k==0&&!s)return warmcall<0>(x,s,y,h,q,r,bytes,st,p,*a,mode,blocks,active,*books);
    return -33;
}
