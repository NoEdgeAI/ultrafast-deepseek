#pragma once
#include "lane24.h"
namespace service24 {
__device__ __forceinline__ void send24(Region*h,Q x,int rank,int k,Q step,Q key){
    Q a=pack(x,key);
    if(a&rare)sweep22::put((Q*)h[1].inputs[rank]+k,side(x,step));
    sweep22::put((Q*)h[0].inputs[rank]+k,a);
}
__device__ __forceinline__ Q read24(Region*h,int k,Q step,Q key,Word*fail){
    Q start=clock64();
    Q a;
    while(true){
        a=sweep22::load((Q*)h[0].output+k);
        if((a&route)==key)break;
        if(clock64()-start>2200000000ull){announce(fail,step);return 0;}
        __nanosleep(90);
    }
    if(!(a&rare))return ordinary(a);
    while(true){
        Q extra=sweep22::load((Q*)h[1].output+k);
        if((extra>>4)==step)return merge(a,extra);
        if(clock64()-start>2200000000ull){announce(fail,step);return 0;}
        __nanosleep(98);
    }
}
template<int Style,bool simulate>
__global__ void show(Region* h,const Q*input,Q*result,unsigned*seq,int r,int n,
                     int workers,int pause,int initial){
    int t=threadIdx.x,block=blockIdx.x,blocks=gridDim.x;
    int f=(workers*block)/blocks,l=(workers*(block+1))/blocks;
    int start=8*((n/8)*f/workers),stop=8*((n/8)*l/workers);
    __shared__ unsigned mark;
    if(!t){mark=seq[block]+1;seq[block]=mark;sweep22::delay(pause*block);}
    __syncthreads();
    const Q step=mark,key=stamp(step);
    for(int j=start+t;j<stop;j+=blockDim.x){
        send24(h,input[j],r,j,step,key);
        if constexpr(simulate)send24(h,input[n+j],1,j,step,key);
    }
    __syncthreads();
    if(!t&&initial)sweep22::delay(initial);
    if constexpr(Style<3){
        if(t<l-f){
            Q origin=clock64();
            while(check(h->exit+f+t)!=step){
                if(clock64()-origin>2200000000ull){announce(h->fault+r,step);break;}
                __nanosleep(80);
            }
        }
        __syncthreads();
        for(int j=start+t;j<stop;j+=blockDim.x)result[j]=sweep22::load((Q*)h->output+j);
    }else{
        __syncthreads();
        for(int j=start+t;j<stop;j+=blockDim.x)result[j]=read24(h,j,step,key,h->fault+r);
    }
}
template<int N>int dispatch(const sweep22::Strategy&a,const void*x,void*y,Region*h,void*host,unsigned*seq,int r,int m,cudaStream_t st){
    if(a.style<10)return ticket22::run<N>(a,x,y,h,host,seq,r,m,st);
    if(a.style>13||a.style<11||a.tiles<1||a.tiles>48||a.weight<a.tiles||a.weight>48)return -1;
    const Q*input=(const Q*)x;Q*output=(Q*)y;
    #define CPU24(K) case 10+K:show<K,false><<<a.tiles,a.threads,0,st>>>(h,input,output,seq,r,m*1280,a.weight,a.skew,a.initial);break
    switch(a.style){CPU24(1);CPU24(2);CPU24(3);default:return -1;}
    #undef CPU24
    return int(cudaPeekAtLastError());
}
}
