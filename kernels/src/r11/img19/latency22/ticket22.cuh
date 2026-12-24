#pragma once
// Experimental inline 64-bit mailbox. Four BF16 values, seven-bit nonzero
// tag, and an escape bit. Full original bits for any out-of-range value.
// The buffer is dedicated to one fixed layout per graph; all used slots
// have a single writer on every iteration. No atomics on system memory.
namespace ticket22 {
using sweep22::H;
using sweep22::load;
using sweep22::put;
using sweep22::delay;
using sweep22::Strategy;
constexpr U FLAG=U(1)<<63;
__device__ __forceinline__ U stamp(unsigned gen){return U(gen)<<56;}
__device__ __forceinline__ bool fresh(U value,unsigned gen){return ((value>>56)&127)==gen;}
__device__ __forceinline__ void write(U* cell,U* extra,U raw,U id,U step){
    U saved=id;bool escape=false;
    #pragma unroll
    for(int j=0;j<4;++j){
       unsigned v=(raw>>(16*j))&65535u;
       unsigned e=(v>>7)&255u;
       unsigned exponent=e==0?63u:e-96;
       escape|=exponent>63u||e==159;
       unsigned word=(v&127u)|((v&32768u)>>2)|((exponent&63u)<<7);
       saved|=U(word)<<(14*j);
    }
    if(escape){
       // No common arrival fence. A rare second cell is self-identifying.
       // The full epoch is not truncated to seven bits in that cell.
       put(extra, (step<<8)|(raw>>56));
       saved=id|FLAG|(raw&0x00ffffffffffffffULL);
    }
    put(cell,saved);
}
__device__ __forceinline__ U decoded(U v,const U*extra,U step,Word*err){
    if(v&FLAG){
       U t=clock64();
       for(;;){
          U x=load(extra);
          if((x>>8)==step)return (v&0x00ffffffffffffffULL)|(x<<56);
          if(clock64()-t>1500000000ULL){announce(err,step);return 0;}
          __nanosleep(60);
       }
    }
    U result=0;
    #pragma unroll
    for(int j=0;j<4;++j){
       unsigned w=(v>>(14*j))&16383u;
       unsigned code=(w>>7)&63u;
       unsigned exp=code==63u?0:code+96;
       unsigned y=(w&127u)|((w&8192u)<<2)|(exp<<7);
       result|=U(y)<<(16*j);
    }
    return result;
}
__device__ __forceinline__ U poll(const U* p,unsigned g,Word* fault){
    U t=clock64();
    for(;;){
      U v=load(p);
      if(fresh(v,g))return v;
      if(clock64()-t>1500000000ULL){announce(fault,g);return 0;}
      __nanosleep(78);
    }
}
template<int N>__device__ __forceinline__ U fsum(U (&a)[N]){
   U r=0;
   #pragma unroll
   for(int j=0;j<4;j++){
       float v=0.f;
       #pragma unroll
       for(int i=0;i<N;i++)v=__fadd_rn(v,__uint_as_float(((unsigned)(a[i]>>(16*j)))<<16));
       r|=U(__bfloat16_as_ushort(__float2bfloat16_rn(v)))<<(16*j);
   }
   return r;
}
template<int N,int Policy>
__global__ void pass(const U* __restrict__ x,U* __restrict__ y,Region*h,unsigned*q,int rank,
                       int n,int skew,int warm,int late,int weight){
    const int i=blockIdx.x,t=threadIdx.x,g=gridDim.x,T=blockDim.x;
    U*sequence=reinterpret_cast<U*>(q);
    U step=sequence[i]+1;
    if(step>=(1ULL<<56)){if(!t)announce(h->fault+rank,step);return;}
    const unsigned id=unsigned((step-1)%127)+1;
    const U tag=stamp(id);
    const int packets=n/16;
    int begin=(packets*i/g)*16,end=(packets*(i+1)/g)*16;
    const int span=(end-begin)/16,den=leg(N,weight,N);
    int lo=begin+16*(span*leg(rank,weight,N)/den);
    int hi=begin+16*(span*leg(rank+1,weight,N)/den);
    Word*error=h->fault+rank;
    U*in=(U*)h->inputs[0],*spill=(U*)h[1].inputs[0];
    U*out=(U*)h->output,*splout=(U*)h[1].output;
    __syncthreads();
    if(!t){sequence[i]=step;delay(i*skew);}
    __syncthreads();
    for(int j=begin+t;j<end-hi+lo;j+=T){
       int k=(j<lo)?j:j+hi-lo, idx=k+rank*(WIDTH/8);
       write(in+idx,spill+idx,x[k],tag,step);
    }
    __syncthreads();
    if(!t)delay(warm);
    if constexpr(Policy&1)if(t<N&&t!=rank)poll(in+t*(WIDTH/8)+hi-1,id,error);
    __syncthreads();
    for(int k=lo+t;k<hi;k+=T){
        U a[N];unsigned redo=0;
        #pragma unroll
        for(int r=0;r<N;r++){
            if(r==rank){a[r]=x[k];continue;}
            int index=k+r*(WIDTH/8);
            a[r]=load(in+index);
            redo|=(!fresh(a[r],id))<<r;
        }
        U start=clock64();
        while(redo){
            if(clock64()-start>1500000000ULL){announce(error,id);break;}
            __nanosleep(75);
            #pragma unroll
            for(int j=0;j<N;j++)if(redo&(1u<<j)){
                a[j]=load(in+j*(WIDTH/8)+k);
                if(fresh(a[j],id))redo&=~(1u<<j);
            }
        }
        #pragma unroll
        for(int r=0;r<N;r++)if(r!=rank){
            int index=k+r*(WIDTH/8);
            a[r]=decoded(a[r],spill+index,step,error);
        }
        U c=fsum<N>(a);y[k]=c;write(out+k,splout+k,c,tag,step);
    }
    __syncthreads();
    if(!t)delay(late);
    if constexpr(Policy&2)if(t<N&&t!=rank){
        int until=begin+16*(span*leg(t+1,weight,N)/den);
        poll(out+until-1,id,error);
    }
    __syncthreads();
    for(int j=begin+t;j<end-hi+lo;j+=T){
        int k=j<lo?j:j+hi-lo;
        U v=poll(out+k,id,error);
        y[k]=decoded(v,splout+k,step,error);
    }
}
template<int N>static inline int run(Strategy cfg,const void*x,void*dst,Region*h,void*host,unsigned*q,
    int rank,int rows,cudaStream_t s){
 if(rows<4||rows>8||rank<0||rank>=N)return -1;
 if(!cfg.key)return sweep22::run<N>(cfg,x,dst,h,host,q,rank,rows,s);
 if(cfg.tiles<1||cfg.tiles>16||cfg.threads<64||cfg.threads>512||cfg.weight<1||cfg.weight>2)return -2;
 #define GO22(S) case S: pass<N,S><<<cfg.tiles,cfg.threads,0,s>>>((const U*)x,(U*)dst,h,q,rank,rows*1280,cfg.skew,cfg.initial,cfg.drain,cfg.weight);break
 switch(cfg.style){GO22(0);GO22(1);GO22(2);GO22(3);default:return -3;}
 #undef GO22
 return int(cudaPeekAtLastError());
}
}
