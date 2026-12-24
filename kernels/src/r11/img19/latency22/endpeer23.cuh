#pragma once
#include "combined.cuh"
namespace feed23 {
using Addr=U;
constexpr int ROW=1280, LANE=2*ROW, BACK=LANE*8;
constexpr int SPAN=BACK*16;
static_assert(SPAN==327680);
using sweep22::delay;
struct Channel {U *window[8];};
template<int G>
__global__ void receive(const U*local,U*y,Channel table,Word*fault,U*seq,int rank,int m,int rawGap,
                       WarmList weights,int nblocks,int hint,const int*active){
    // First 5 CTAs on every card are owners; all senders ran on the same
    // stream before this point. Nothing in an owner depends on an output
    // CTA. Every rank refreshes every one of its active slots on each step.
    int t=threadIdx.x,i=blockIdx.x;
    if(i>=G){
       if(active&&(*active&2))warm16(weights,hint,i-G,nblocks,(*active&4)!=0);
       return;
    }
    int stripe=i%(G/8),source=(rank+i/(G/8))&7;
    int width=32*m,interval=5*width;
    int start=16*((interval/16)*stripe/(G/8)),bound=16*((interval/16)*(stripe+1)/(G/8));
    U step=seq[i]+1;
    if(step>=1ull<<44){if(!t)announce(fault,step);return;}
    unsigned gen=(step-1)%127+1;
    U tag=ticket22::stamp(gen);
    U*mine=table.window[rank];
    __syncthreads();
    if(!t){seq[i]=step;if(source!=rank&&rawGap)delay(rawGap);}
    __syncthreads();
    for(int j=start+t;j<bound;j+=blockDim.x){
        int col=8*(j/width)+source;
        int idx=j%width,row=idx/32;
        int where=row*1280+col*32+(idx&31);
        if(source==rank){
           U values[8];unsigned again=0;
           #pragma unroll
           for(int peer=0;peer<8;peer++){
               if(peer==rank){values[peer]=local[where];continue;}
               values[peer]=sweep22::load(mine+peer*LANE+j);
               again|=unsigned(!ticket22::fresh(values[peer],gen))<<peer;
           }
           U since=clock64();
           while(again){
               if(clock64()-since>1500000000ull){announce(fault,step);break;}
               __nanosleep(60);
               #pragma unroll
               for(int p=0;p<8;p++)if(again&(1u<<p)){
                   values[p]=sweep22::load(mine+p*LANE+j);
                   if(ticket22::fresh(values[p],gen))again&=~(1u<<p);
               }
           }
           #pragma unroll
           for(int p=0;p<8;p++)if(p!=rank)
               values[p]=ticket22::decoded(values[p],mine+p*LANE+ROW+j,step,fault);
           U result=ticket22::fsum<8>(values);
           y[where]=result;
           #pragma unroll
           for(int d=0;d<8;d++)if(d!=rank){
               U*dst=table.window[d]+BACK+rank*LANE+j;
               ticket22::write(dst,dst+ROW,result,tag,step);
           }
        }else{
            U*where_out=mine+BACK+source*LANE+j;
            U value=ticket22::poll(where_out,gen,fault);
            y[where]=ticket22::decoded(value,where_out+ROW,step,fault);
        }
    }
}
}
extern "C" int endpeer23(const U*local,U*y,const feed23::Channel*channels,Word*err,U*seq,
   int rank,int m,int teams,int delay,const WarmList*list,const int*flag,int mode,int blocks,cudaStream_t st){
 if(!local||!y||!channels||!err||!seq||!list||!flag||rank<0||rank>=8||m<4||m>8||blocks<0||blocks>256||delay<0||delay>8000)return -94;
 if(mode<1||mode>7||(blocks&&!admissible(*list)))return -95;
 for(int i=0;i<8;i++)if(!channels->window[i]||((uintptr_t)channels->window[i]&127))return -96;
 #define DO23(N) case N:feed23::receive<N><<<N+blocks,256,0,st>>>(local,y,*channels,err,seq,rank,m,delay,*list,blocks,mode,flag);break
 switch(teams){DO23(8);DO23(16);DO23(24);DO23(40);default:return -97;}
 #undef DO23
 return int(cudaPeekAtLastError());
}
extern "C" int area23(){return feed23::SPAN;}

