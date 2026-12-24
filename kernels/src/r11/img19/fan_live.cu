// Replay-safe small header flags and int-vector all-gather. Same transfer order
// per source, same two buffers and monotonically increasing sequence as R18.
// Zero gate executes the original algorithm in the captured graph.
#include "../../engine/xfer.cu"
__device__ __forceinline__ void price20(Flags* f,const Cell* slot,unsigned long long step){
    auto start=clock64();int t=0;
    while(get(slot)!=step){
        if((++t&63)==0 && (clock64()-start>14000000000ULL||get(&f->error)))asm volatile("trap;");
        __nanosleep(96);
    }
}
__global__ void draw20(const uint4* __restrict__ src,uint4* __restrict__ out,Flags* f,unsigned* seq,int rank,int nu,int stride,const unsigned* gate){
 const int t=threadIdx.x;
 const bool enabled=*gate!=0;
 unsigned gen=*seq+1;int parity=gen&1;
 uint4 *mem=(uint4*)((uint8_t*)f+HDR)+parity*8*stride;
 for(int j=t;j<nu;j+=blockDim.x)mem[rank*stride+j]=src[j];
 __threadfence_system();__syncthreads();
 if(!t)put(f->fence[parity]+rank,gen);
 if(!enabled){
   if(t<8&&t!=rank)await_flag(f,f->fence[parity]+t,gen);
   __syncthreads();
   for(int j=t;j<nu*8;j+=blockDim.x){
     int who=j/nu,z=j%nu;
     out[j]=who==rank?src[z]:mem[who*stride+z];
   }
 }else{
   const int w=t>>5;
   const int who=w&7,lane=t&31,group=w>>3,total=blockDim.x>>8;
   if(nu<=64){
     if(t<8&&t!=rank)price20(f,f->fence[parity]+t,gen);
     __syncthreads();
   }else{
     if(group==0&&lane==0&&who!=rank)price20(f,f->fence[parity]+who,gen);
     int bar=who+1,participants=total*32;
     asm volatile("bar.sync %0, %1;"::"r"(bar),"r"(participants):"memory");
   }
   const uint4* from=who==rank?src:mem+who*stride;
   for(int j=group*32+lane;j<nu;j+=total*32)out[who*nu+j]=from[j];
   __syncthreads();
 }
 if(!t)*seq=gen;
}
extern "C" int small_gather20(void *in,void *out,void *dev,void *host,void *seq,int rank,int bytes,int stride,int workers,cudaStream_t stream,const unsigned *gate){
 if(!gate||bytes%16||bytes>stride||stride%16||bytes<=0||rank<0||rank>=8)return -1;
 const int nt=bytes<=512?256:bytes<=1024?512:1024;
 draw20<<<1,nt,0,stream>>>((const uint4*)in,(uint4*)out,(Flags*)dev,(unsigned*)seq,rank,bytes/16,stride/16,gate);
 return cudaPeekAtLastError();
}
