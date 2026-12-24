#include "combined.cuh"
namespace ffn22 {
__device__ __forceinline__ int pos(int k,int m){int tile=k/(32*m);return ((k/32)-tile*m)*1280+tile*32+(k&31);}
__global__ void finish(const U*__restrict__ local,U*__restrict__ out,Region*h,U*seq,int rank,int m,int bands,int ratio,int gap,
                       WarmList table,const int* active,int mode){
 int i=blockIdx.x,t=threadIdx.x,T=blockDim.x;
 if(i>=bands){if(active&&(*active&2))warm16(table,mode,i-bands,gridDim.x-bands,(*active&4)!=0);return;}
 U step=seq[i]+1;unsigned id=(step-1)%127+1;U tag=ticket22::stamp(id);
 int base=((m*80)*i/bands)*16,end=((m*80)*(i+1)/bands)*16;
 int units=(end-base)/16,den=leg(8,ratio,8);
 int lo=base+16*(units*leg(rank,ratio,8)/den);
 int hi=base+16*(units*leg(rank+1,ratio,8)/den);
 auto*fault=h->fault+rank;
 __syncthreads();
 if(!t){seq[i]=step;sweep22::delay(gap*i);}
 __syncthreads();
 for(int k=lo+t;k<hi;k+=T){
    U v[8];unsigned retry=0;
    #pragma unroll
    for(int d=0;d<8;d++){
       if(d==rank){v[d]=local[pos(k,m)];continue;}
       v[d]=sweep22::load((U*)h->inputs[d]+k);
       retry|=unsigned(!ticket22::fresh(v[d],id))<<d;
    }
    U start=clock64();
    while(retry){
       if(clock64()-start>1500000000ULL){announce(fault,step);break;}
       __nanosleep(66);
       #pragma unroll
       for(int d=0;d<8;d++)if(retry&(1u<<d)){
          v[d]=sweep22::load((U*)h->inputs[d]+k);
          if(ticket22::fresh(v[d],id))retry&=~(1u<<d);
       }
    }
    #pragma unroll
    for(int d=0;d<8;d++)if(d!=rank)v[d]=ticket22::decoded(v[d],(U*)h[1].inputs[d]+k,step,fault);
    U a=ticket22::fsum<8>(v);out[pos(k,m)]=a;
    ticket22::write((U*)h->output+k,(U*)h[1].output+k,a,tag,step);
 }
 __syncthreads();if(!t)sweep22::delay(630);__syncthreads();
 for(int j=base+t;j<end-hi+lo;j+=T){
    int k=j<lo?j:j+hi-lo;
    U got=ticket22::poll((U*)h->output+k,id,fault);
    out[pos(k,m)]=ticket22::decoded(got,(U*)h[1].output+k,step,fault);
 }
}

}
extern "C" int endbus22(const U* local,U*y,Region*host,U*epoch,int rank,int m,
                 const WarmList*list,const int*enable,int mode,int blocks,cudaStream_t stream){
    if(!local||!y||!host||!epoch||!list||!enable||m<4||m>7||rank<0||rank>=8)return -91;
    if(mode<1||mode>7||blocks<1||blocks>512||!admissible(*list))return -92;
    const int bands=m==6?6:8;
    const int weight=(m==4||m==6)?2:1;
    const int gap=m==6?333:m==7?250:0;
    ffn22::finish<<<bands+blocks,256,0,stream>>>(local,y,host,epoch,rank,m,bands,weight,gap,*list,enable,mode);
    return int(cudaPeekAtLastError());
}
extern "C" int roomend22(){return int(sizeof(Region));}
