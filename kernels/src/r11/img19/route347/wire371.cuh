#pragma once
#include "packet371.h"

namespace wire371 {
using namespace packet371;
using sweep22::delay;
using sweep22::load;
using sweep22::put;
constexpr int pitch=WIDTH/8;
constexpr int rowWords=1280;

__device__ __forceinline__ void send(U* cell,U* spill,U raw,U id,U step) {
    U compressed=bits(raw,id);
    if (compressed & extra) put(spill,extension(raw,step));
    put(cell,compressed);
}

__device__ __forceinline__ U decode(U v,const U* spill,U step,Word* fault) {
    if (!(v & extra)) return plain(v);
    auto start=clock64();
    for (;;) {
        U high=load(spill);
        if ((high>>4)==step) return wide(v,high);
        if (clock64()-start>1800000000ULL) {
            announce(fault,step);
            return 0;
        }
        __nanosleep(64);
    }
}

template<int Count>
__device__ __forceinline__ void receive(const U* data,const int (&indices)[Count],
                                        U (&buffer)[Count],U id,Word* fault) {
    unsigned pending=0;
    #pragma unroll
    for (int j=0;j<Count;j++) buffer[j]=indices[j]<0?id:load(data+indices[j]);
    #pragma unroll
    for (int j=0;j<Count;j++) pending|=unsigned(!fresh(buffer[j],id))<<j;
    auto start=clock64();
    while (pending) {
        if (clock64()-start>1800000000ULL) {
            announce(fault,id);
            return;
        }
        __nanosleep(70);
        #pragma unroll
        for (int j=0;j<Count;j++) if (pending&(1u<<j)) buffer[j]=load(data+indices[j]);
        #pragma unroll
        for (int j=0;j<Count;j++) if (fresh(buffer[j],id)) pending&=~(1u<<j);
    }
}

__device__ __forceinline__ int cut(int r,int weight) {
    return 16*(80*leg(r,weight,8)/leg(8,weight,8));
}

__device__ __forceinline__ void send_column(const U* x,Region* host,const U* epochs,
                                             int rank,int m,int task,int weight,int skip) {
    int t=threadIdx.x;
    if(t>=8*m)return;
    int row=t/8, column=task*8+(t&7);
    if(skip && column>=cut(rank,weight) && column<cut(rank+1,weight))return;
    int index=row*rowWords+column;
    U step=epochs[0]+1;
    if(step>=(1ULL<<59)) {
        announce(host->fault+rank,step);
        return;
    }
    auto primary=reinterpret_cast<U*>(host->inputs[rank]);
    auto secondary=reinterpret_cast<U*>(host[1].inputs[rank]);
    send(primary+index,secondary+index,x[index],stamp(step),step);
}

__device__ __forceinline__ void cpu_result(int i,Region* host,U* epoch,U* y,
                                            int rank,int count,int layout,int warm) {
    int t=threadIdx.x,sub=i%count,row=i/count;
    int first=layout ? sub : sub*160/count;
    int last=layout ? 160 : (sub+1)*160/count;
    int distance=layout ? count : 1;
    U step=epoch[i]+1;
    __syncthreads();
    if (!t) {
        epoch[i]=step;
        delay(warm);
        U origin=clock64();
        while (check(&host->exit[i])!=step) {
            if (clock64()-origin>1800000000ULL) {
                announce(host->fault+rank,step);
                break;
            }
            __nanosleep(89);
        }
    }
    __syncthreads();
    auto result=reinterpret_cast<U*>(host->output);
    for (int j=t;;j+=blockDim.x) {
        int tile=first+(j/8)*distance;
        if (tile>=last)break;
        int loc=row*rowWords+tile*8+j%8;
        y[loc]=load(result+loc);
    }
}

template<bool Early>
__device__ __forceinline__ void gpu_result(int i,const U* x,U* y,Region* host,
                                            U* epoch,int rank,int skew,int warm,int late,int weight) {
    int t=threadIdx.x;
    U step=epoch[i]+1;
    U tag=stamp(step);
    int offset=i*rowWords;
    int lo=cut(rank,weight);
    int hi=cut(rank+1,weight);
    int rest=rowWords+lo-hi;
    U* sends=reinterpret_cast<U*>(host->inputs[0])+offset;
    U* spills=reinterpret_cast<U*>(host[1].inputs[0])+offset;
    U* dest=reinterpret_cast<U*>(host->output)+offset;
    U* wideDest=reinterpret_cast<U*>(host[1].output)+offset;
    Word* fault=host->fault+rank;
    __syncthreads();
    if(!t) {
        epoch[i]=step;
        delay(i*skew);
    }
    __syncthreads();
    if constexpr(!Early) {
        for(int j=t;j<rest;j+=256) {
            int col=j<lo?j:j+hi-lo;
            int off=col+rank*pitch;
            send(sends+off,spills+off,x[offset+col],tag,step);
        }
        __syncthreads();
    }
    if (!t) delay(warm);
    __syncthreads();
    for(int col=lo+t;col<hi;col+=256) {
        int address[7];
        U words[7], v[8];
        #pragma unroll
        for(int r=0;r<7;r++)address[r]=col+(r+(r>=rank))*pitch;
        receive(sends,address,words,tag,fault);
        #pragma unroll
        for(int r=0;r<7;r++)words[r]=decode(words[r],spills+address[r],step,fault);
        U local=x[offset+col];
        #pragma unroll
        for(int r=0;r<8;r++) {
            if(r==0)v[r]=rank==0?local:words[0];
            else if(r==7)v[r]=rank==7?local:words[6];
            else v[r]=r==rank?local:(rank<r?words[r-1]:words[r]);
        }
        auto sum=ticket22::fsum<8>(v);
        y[offset+col]=sum;
        send(dest+col,wideDest+col,sum,tag,step);
    }
    __syncthreads();
    if(!t)delay(late);
    __syncthreads();
    int keys[5];
    U packet[5];
    #pragma unroll
    for (int j=0;j<5;j++) {
        int pos=(4-j)*256+t;
        keys[j]=pos>=rest ? -1 : (pos<lo?pos:pos+hi-lo);
    }
    receive(dest,keys,packet,tag,fault);
    #pragma unroll
    for (int j=0;j<5;j++) {
        int k=keys[j];
        if(k>=0)y[offset+k]=decode(packet[j],wideDest+k,step,fault);
    }
}
}
