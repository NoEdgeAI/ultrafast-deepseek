// A second, independently built implementation to test staggered TP arrivals.
// Preserve two system scoped handshakes per segment and the original sum order.
#include "joint.cu"
namespace p14 {
using bf=__nv_bfloat16;
template<int K>
__device__ __forceinline__ Vec value(const Vec*x,const Vec*s,int j){
    if constexpr(K==0)return x[j];else return joint::combine<6>(x,s,j);
}
template<int N,int K>
__device__ __forceinline__ Vec accumulate(Vec *v, const Vec*x,const Vec*s,Region*h,
                                         int rank,int j,int offset,int step){
    Vec t[N];
    #pragma unroll
    for(int z=0;z<N;z++){
        if(v)t[z]=v[step*z+offset];
        else t[z]=(z==rank)?value<K>(x,s,j):((const Vec*)h->inputs[z])[j];
    }
    Vec r;
    #pragma unroll
    for(int k=0;k<8;k++){
        float sum=0.f;
        #pragma unroll
        for(int z=0;z<N;z++)sum=__fadd_rn(sum,__bfloat162float(reinterpret_cast<bf*>(&t[z])[k]));
        reinterpret_cast<bf*>(&r)[k]=__float2bfloat16_rn(sum);
    }
    return r;
}
template<int N,int K,bool Intake,bool Return>
__global__ void overlap(const Vec*__restrict__ x, const Vec*__restrict__ shared, Vec*__restrict__ y,
                        Region*h,unsigned* sequence, int rank,int n,int weight,int pace){
    const int tx=threadIdx.x, i=blockIdx.x, t=blockDim.x, tiles=gridDim.x;
    const int first=4*(n/4*i/tiles), last=4*(n/4*(i+1)/tiles), groups=(last-first)/4;
    const int den=leg(N,weight,N);
    const int lo=first+4*(groups*leg(rank,weight,N)/den), hi=first+4*(groups*leg(rank+1,weight,N)/den);
    // Each peer owns whole warps. No cross-warp dependency on other peers
    // while waiting for the source's system-release ticket.
    const int warp=tx>>5, lane=tx&31;
    const int peer=warp%N, stride=t/N, u=(warp/N)*32+lane;
    unsigned id=sequence[i]+1;
    U ticket=(U(id)<<32)|n;
    unsigned *ready=sequence+32;
    Vec *buf=(Vec*)h->inputs[rank],*out=(Vec*)h->output;
    extern __shared__ Vec slab[];
    __syncthreads();
    if(tx==0){
        sequence[i]=id;
        if(pace>16&&i>0){
            auto start=clock64();
            while(clock64()-start<U(pace)*i)__nanosleep(48);
        }else if(pace>0&&pace<=16&&i>=pace){
            auto start=clock64();
            while(staged::local_get(ready+i-pace)!=id){
                if(clock64()-start>3500000000ULL){announce(&h->fault[rank],ticket);break;}
                __nanosleep(48);
            }
        }
    }
    __syncthreads();
    for(int j=first+tx;j<last-(hi-lo);j+=t){
        int pos=j<lo?j:j+hi-lo;
        buf[pos]=value<K>(x,shared,pos);
    }
    __syncthreads();
    if(!tx){
        if(pace>0&&pace<=16)staged::local_signal(ready+i,id);
        announce(&h->enter[2*i][rank],ticket);
    }
    // Multiple warps of a peer each acquire the same release. All lanes in
    // that warp participate in syncwarp before any payload load.
    if constexpr(Intake){
        if(!lane&&peer!=rank)arrive(&h->enter[2*i][peer],ticket,&h->fault[rank]);
        __syncwarp();
        for(int j=lo+u;j<hi;j+=stride){
            const Vec a=peer==rank?value<K>(x,shared,j):((const Vec*)h->inputs[peer])[j];
            slab[(hi-lo)*peer+j-lo]=a;
        }
    }else{
        if(tx<N&&tx!=rank)arrive(&h->enter[2*i][tx],ticket,&h->fault[rank]);
    }
    __syncthreads();
    for(int j=lo+tx;j<hi;j+=t){
        Vec a=accumulate<N,K>(Intake?slab:nullptr,x,shared,h,rank,j,j-lo,hi-lo);
        out[j]=a;y[j]=a;
    }
    __syncthreads();
    if(!tx)announce(&h->enter[2*i+1][rank],ticket);
    // Consumption of every remote ticket is mandatory, even for an empty
    // slot. This prevents inputs or results from being reused too soon.
    if constexpr(Return){
        if(peer!=rank){
            if(!lane)arrive(&h->enter[2*i+1][peer],ticket,&h->fault[rank]);
            __syncwarp();
            int l=first+4*(groups*leg(peer,weight,N)/den);
            int r=first+4*(groups*leg(peer+1,weight,N)/den);
            for(int j=l+u;j<r;j+=stride)y[j]=out[j];
        }
    }else{
        if(tx<N&&tx!=rank)arrive(&h->enter[2*i+1][tx],ticket,&h->fault[rank]);
        __syncthreads();
        for(int j=first+tx;j<last-(hi-lo);j+=t){
            int pos=j<lo?j:j+hi-lo;
            y[pos]=out[pos];
        }
    }
}
template<int N,int K>
int run(const Vec*src,const Vec*s,Vec*y,Region*h,unsigned*q,int rank,int bytes,cudaStream_t st,Plan p){
    if(bytes%10240||bytes<40960||bytes>81920||!src||!y||!q||!h||(K==6&&!s)||p.send<2||p.send>16||
       p.tuning<1||p.tuning>2||p.threads%256||p.threads>1024||p.threads<256||rank<0||rank>=N||p.recv<0||p.recv>14000)return -21;
    int group=((bytes/64)+p.send-1)/p.send,den=N==8?6+p.tuning*2:2;
    int count=N==8&&(rank==0||rank==6)?p.tuning:1;
    int smem=((group*count+den-1)/den)*64*N;
    if(p.algorithm!=51&&smem>49152)return -22;
    #define CALL(A,B) overlap<N,K,A,B><<<p.send,p.threads,A?smem:0,st>>>(src,s,y,h,q,rank,bytes/16,p.tuning,p.recv)
    switch(p.algorithm){
        case 51:CALL(false,true);break;
        case 52:CALL(true,false);break;
        case 53:CALL(true,true);break;
        default:return -23;
    }
    #undef CALL
    return int(cudaPeekAtLastError());
}
}
extern "C" int perpeer(const Vec*src,const Vec*s,Vec*y,Region*h,unsigned*q,int rank,int bytes,cudaStream_t st,Plan p,int k){
    if(p.nr==8){
        if(k==0)return p14::run<8,0>(src,s,y,h,q,rank,bytes,st,p);
        if(k==6)return p14::run<8,6>(src,s,y,h,q,rank,bytes,st,p);
    }else if(p.nr==2){
        if(k==0)return p14::run<2,0>(src,s,y,h,q,rank,bytes,st,p);
        if(k==6)return p14::run<2,6>(src,s,y,h,q,rank,bytes,st,p);
    }
    return -24;
}
