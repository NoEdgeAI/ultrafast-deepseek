#include "pipeline8.cu"
namespace staged {
template<int N,int Style,int Phase>
__global__ void stripe20(const Vec* __restrict__ x,Vec* __restrict__ y,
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
    const int who=tx>>5,lane=tx&31;
    if constexpr(Phase==3||Phase==4){
        __shared__ Vec inputs20[8][192];
        if(!lane&&who!=rank)arrive(&h->enter[2*i][who],ticket,&h->fault[rank]);
        __syncwarp();
        const Vec* from=who==rank?x:(const Vec*)h->inputs[who];
        for(int j=lo+lane;j<hi;j+=32)inputs20[who][j-lo]=from[j];
        __syncthreads();
        if(tx<hi-lo){
            Vec samples[8],val;
            #pragma unroll
            for(int r=0;r<8;r++)samples[r]=inputs20[r][tx];
            #pragma unroll
            for(int k=0;k<8;k++){
                float sum=0;
                #pragma unroll
                for(int r=0;r<8;r++)sum+=__bfloat162float(((__nv_bfloat16*)&samples[r])[k]);
                ((__nv_bfloat16*)&val)[k]=__float2bfloat16_rn(sum);
            }
            out[lo+tx]=val;y[lo+tx]=val;
        }
    }else{
    if(tx<N&&tx!=rank)arrive(&h->enter[2*i][tx],ticket,&h->fault[rank]);
    __syncthreads();
    mark(3);
    for(int j=lo+tx;j<hi;j+=t){
        auto val=reduce_all<N>(x,h,rank,j);
        out[j]=val;y[j]=val;
    }
    }
    __syncthreads();
    mark(4);
    if(tx==0)announce(&h->enter[2*i+1][rank],ticket);
    if constexpr(Phase==1||Phase==2||Phase==4){
        if constexpr(Phase==2){
            if(tx<N&&tx!=rank)arrive(&h->enter[2*i+1][tx],ticket,&h->fault[rank]);
            __syncthreads();
        }else{
            if(!lane&&who!=rank)arrive(&h->enter[2*i+1][who],ticket,&h->fault[rank]);
            __syncwarp();
        }
        if(who!=rank){
            int from=first+4*(groups*leg(who,weight,N)/den);
            int until=first+4*(groups*leg(who+1,weight,N)/den);
            for(int j=from+lane;j<until;j+=32)y[j]=out[j];
        }
    }else{
    if(tx<N&&tx!=rank)arrive(&h->enter[2*i+1][tx],ticket,&h->fault[rank]);
    __syncthreads();
    mark(5);
    for(int j=first+tx;j<last-(hi-lo);j+=t){
        int pos=j<lo?j:j+hi-lo;
        y[pos]=out[pos];
    }
    }
    if(times){__syncthreads();mark(6);}
}
}

inline void ops20(int mode,int size,Vec*x,Vec*y,Region* base,unsigned* seq,int rank,cudaStream_t st,Plan p){
    const int count=p.send,weight=p.tuning;
    assert(size>=40960&&size<=81920&&size%10240==0);
    assert(count>=3&&count<=8&&weight>=1&&weight<=2&&p.threads==256);
    #define S20(S,M) staged::stripe20<8,S,M><<<p.send,p.threads,0,st>>>(x,y,base,seq,rank,size/16,count,weight,p.recv,nullptr)
    #define SET20(M) if(mode==M){if(p.algorithm==41){S20(1,M);}else{S20(4,M);}return;}
    if(mode==0){assert(!advance(x,y,base,base,seq,rank,size,st,p,nullptr));return;}
    SET20(1)
    SET20(2)
    SET20(3)
    SET20(4)
    abort();
    #undef SET20
    #undef S20
}
