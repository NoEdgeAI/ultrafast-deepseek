
#include "pipeline8.cu"
namespace joint {
using bf=__nv_bfloat16;
__device__ __forceinline__ Vec add_bf(Vec a,Vec b){
    Vec w;
    #pragma unroll
    for(int j=0;j<4;j++){
        reinterpret_cast<__nv_bfloat162*>(&w)[j]=__hadd2(
            reinterpret_cast<const __nv_bfloat162*>(&a)[j],reinterpret_cast<const __nv_bfloat162*>(&b)[j]);
    }
    return w;
}
__device__ __forceinline__ Vec six(const Vec* x,int i){
    Vec w;
    int row=i/640, col=i%640;
    Vec samples[6];
    #pragma unroll
    for(int j=0;j<6;j++)samples[j]=x[(6*row+j)*640+col];
    #pragma unroll
    for(int j=0;j<8;j++){
        float v=0.f;
        #pragma unroll
        for(int k=0;k<6;k++)v=__fadd_rn(v,__bfloat162float(reinterpret_cast<bf*>(&samples[k])[j]));
        reinterpret_cast<bf*>(&w)[j]=__float2bfloat16_rn(v);
    }
    return w;
}
template<int K>
__device__ __forceinline__ Vec combine(const Vec* x,const Vec* shared,int i){
    Vec v;
    if constexpr(K==6)v=six(x,i);else v=x[i];
    return add_bf(shared[i],v);
}
template<int N,int K>
__device__ __forceinline__ Vec reduce_local(const Vec*x,const Vec*shared,Region*h,int rank,int i){
    Vec u[N];
    #pragma unroll
    for(int j=0;j<N;j++)u[j]=j==rank?combine<K>(x,shared,i):((const Vec*)h->inputs[j])[i];
    Vec v;
    #pragma unroll
    for(int k=0;k<8;k++){
        float sum=0;
        #pragma unroll
        for(int j=0;j<N;j++)sum=__fadd_rn(sum,__bfloat162float(reinterpret_cast<bf*>(&u[j])[k]));
        reinterpret_cast<bf*>(&v)[k]=__float2bfloat16_rn(sum);
    }
    return v;
}
__global__ void local_six(const Vec*x,Vec*dst,int n){
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    if(i<n)dst[i]=six(x,i);
}
__global__ void local_add(const Vec*x,const Vec*shared,Vec*dst,int n){
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    if(i<n)dst[i]=add_bf(shared[i],x[i]);
}
using staged::local_get;
using staged::local_signal;
template<int N,int Style,int K>
__global__ void joint_sequence(const Vec* __restrict__ x,const Vec* __restrict__ shared,Vec* __restrict__ y,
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
        buf[pos]=combine<K>(x,shared,pos);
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
        auto val=reduce_local<N,K>(x,shared,h,rank,j);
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
template<int K> int apply_joint(const void*x,const void*shared,void*y,void*dev,void*host,void*q,int rank,int bytes,cudaStream_t st,Plan p,U*times){
    if(p.nr!=2&&p.nr!=8)return -1;
    if(bytes<=0||bytes%512||bytes>WIDTH||rank<0||rank>=p.nr||p.send<2||p.send>16||
       p.nw!=0||p.tuning<1||p.tuning>3||p.threads<64||p.threads>1024||p.recv<=0)return -3;
    #define Q(N,S) joint::joint_sequence<N,S,K><<<p.send,p.threads,0,st>>>((const Vec*)x,(const Vec*)shared,(Vec*)y,(Region*)dev,(unsigned*)q,rank,bytes/16,p.send,p.tuning,p.recv,times)
    #define GO(S) case 40+S:if(p.nr==8){Q(8,S);}else{Q(2,S);}break;
    switch(p.algorithm){GO(1);GO(4);default:return -5;}
    #undef GO
    #undef Q
    return int(cudaPeekAtLastError());
}

extern "C" int joint_reduce(const void*x,const void*shared,void*y,void*dev,void*host,void*q,
                     int rank,int bytes,cudaStream_t st,Plan p,int k){
    if(bytes%10240||bytes<40960||bytes>81920||!x||!y||!q||!shared||!dev)return -8;
    if(k==6)return apply_joint<6>(x,shared,y,dev,host,q,rank,bytes,st,p,nullptr);
    if(k==1)return apply_joint<1>(x,shared,y,dev,host,q,rank,bytes,st,p,nullptr);
    return -9;
}
extern "C" int dispatch_trial(const Vec* x,const Vec* shared,Vec*y,Vec*z,Vec*w,void*h,unsigned*q,int rank,int size,cudaStream_t st,Plan p,int variant){
    int n=size/16;
    if(variant!=2)joint::local_six<<<(n+255)/256,256,0,st>>>(x,z,n);
    if(variant==0){
        joint::local_add<<<(n+255)/256,256,0,st>>>(z,shared,w,n);
        return advance(w,y,h,h,q,rank,size,st,p,nullptr);
    }
    return joint_reduce(variant==1?z:x,shared,y,h,h,q,rank,size,st,p,variant==1?1:6);
}
