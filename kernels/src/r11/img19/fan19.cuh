// Standalone comparison of whole-CTA and per-source shared-memory all-gather.
// Never drop, compress or reorder bytes in the consumer output.
// Include after the original xfer.cu for its exact host region and flag protocol.
#pragma once
template<int N,int Mode>
__global__ void grouped19(const uint4* __restrict__ src,uint4* __restrict__ out,Flags* f,unsigned* seq,int rank,int nu,int stride){
 const int t=threadIdx.x;
 unsigned gen=*seq+1;int parity=gen&1;
 uint4 *mem=(uint4*)((uint8_t*)f+HDR)+parity*8*stride;
 for(int j=t;j<nu;j+=blockDim.x)mem[rank*stride+j]=src[j];
 __threadfence_system();__syncthreads();
 if(!t)put(f->fence[parity]+rank,gen);
 if constexpr(Mode==0){
   if(t<N&&t!=rank)await_flag(f,f->fence[parity]+t,gen);
   __syncthreads();
   for(int j=t;j<nu*N;j+=blockDim.x){
     int who=j/nu,z=j%nu;
     out[j]=who==rank?src[z]:mem[who*stride+z];
   }
 }else{
   const int w=t>>5;
   const int who=Mode==3?((w+rank)&(N-1)):(w&(N-1));
   const int lane=t&31,group=w/N,total=blockDim.x/(N*32);
   if constexpr(Mode==2){
     if(t<N&&t!=rank)await_flag(f,f->fence[parity]+t,gen);
     __syncthreads();
   }else{
     // Grouped warps can copy an available source before late senders arrive.
     // A source with fewer bytes still participates in every generation.
     if(lane==0&&who!=rank)await_flag(f,f->fence[parity]+who,gen);
     __syncwarp();
   }
   const uint4* from=who==rank?src:mem+who*stride;
   for(int j=group*32+lane;j<nu;j+=total*32)out[who*nu+j]=from[j];
   __syncthreads();
 }
 if(!t)*seq=gen;
}
template<int N>
inline void op19(int mode,int bytes,int stride,uint4* x,uint4* y,Flags* f,unsigned* seq,int rank,cudaStream_t st){
 const int nt=bytes<=512?256:bytes<=1024?512:1024;
 const int nu=bytes/16;
 if(!mode){
    if constexpr(N==8)tiny_ag<<<1,nt,0,st>>>(x,y,f,seq,rank,nu,stride/16);
    else grouped19<N,0><<<1,nt,0,st>>>(x,y,f,seq,rank,nu,stride/16);
 }else if(mode==1)grouped19<N,1><<<1,nt,0,st>>>(x,y,f,seq,rank,nu,stride/16);
 else if(mode==2)grouped19<N,2><<<1,nt,0,st>>>(x,y,f,seq,rank,nu,stride/16);
 else if(mode==3)grouped19<N,3><<<1,nt,0,st>>>(x,y,f,seq,rank,nu,stride/16);
}
