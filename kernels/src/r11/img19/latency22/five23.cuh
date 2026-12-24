#pragma once
// Five exact BF16 scalars per aligned 64-bit word on the common path.
// Bits [63:62] are generation 1..3. Bits [61:60] choose an interval or
// indicate that the missing 20 bits are in the independently versioned tail.
// Only fixed shape, fixed ownership routes can reuse the same buffers.
namespace five23 {
using sweep22::H;
using sweep22::load;
using sweep22::put;
using sweep22::delay;
using sweep22::Strategy;
struct Raw { H v[5]; };
static_assert(sizeof(Raw)==10);
constexpr U payload=(1ull<<60)-1;
__device__ __forceinline__ int where(int index){return (index>>5)*160+(index&31);}
__device__ __forceinline__ Raw get(const H*x,int slot){
 Raw result;
 int start=where(slot);
 #pragma unroll
 for(int j=0;j<5;j++)result.v[j]=x[start+j*32];
 return result;
}
__device__ __forceinline__ void save(H*out,int slot,Raw v){
 int start=where(slot);
 #pragma unroll
 for(int j=0;j<5;j++)out[start+j*32]=v.v[j];
}
__device__ __forceinline__ bool fresh(U x,unsigned id){return unsigned(x>>62)==id;}
template<int Type>
__device__ __forceinline__ void post(U*slot,U*spill,Raw a,unsigned gen,U step){
   unsigned e[5];unsigned high=0;
   #pragma unroll
   for(int j=0;j<5;j++){
       e[j]=(a.v[j]>>7)&255;
       high=max(high,e[j]);
   }
   unsigned code=Type&1?1u:(high>124?2u:high>117?1u:0u);
   unsigned base=103u+7u*code;U tag=U(gen)<<62;
   U value=tag|(U(code)<<60);bool escape=false;
   #pragma unroll
   for(int j=0;j<5;j++){
       unsigned r=e[j]==0?15:e[j]-base;
       escape|=(e[j]!=0&&r>=15);
       unsigned z=(a.v[j]&127u)|((a.v[j]&0x8000u)>>4)|((r&15u)<<7);
       value|=U(z)<<(j*12);
   }
   if(escape){
      U lo=U(a.v[0])|(U(a.v[1])<<16)|(U(a.v[2])<<32)|(U(a.v[3]&4095u)<<48);
      U hi=U(a.v[3]>>12)|(U(a.v[4])<<4);
      put(spill,(step<<20)|hi);
      value=tag|(3ull<<60)|lo;
   }
   put(slot,value);
}
__device__ __forceinline__ U wait_for(const U*p,unsigned id,Word*fail){
    U start=clock64();
    while(true){
       U v=load(p);
       if(fresh(v,id))return v;
       if(clock64()-start>1500000000ull){announce(fail,id);return v;}
       __nanosleep(70);
    }
}
__device__ __forceinline__ Raw decode(U a,const U*spill,U step,Word*fail){
   Raw result;
   unsigned region=unsigned(a>>60)&3u;
   if(region==3){
      U start=clock64();U top=0;
      while(true){
          top=load(spill);
          if((top>>20)==step)break;
          if(clock64()-start>1500000000ull){announce(fail,step);break;}
          __nanosleep(69);
      }
      result.v[0]=H(a);result.v[1]=H(a>>16);result.v[2]=H(a>>32);
      result.v[3]=H(((a>>48)&4095)|(top<<12));result.v[4]=H(top>>4);
      return result;
   }
   unsigned low=103u+7u*region;
   #pragma unroll
   for(int j=0;j<5;j++){
      unsigned z=unsigned(a>>(j*12))&4095u;
      unsigned encoded=(z>>7)&15u;
      unsigned exponent=encoded==15u?0u:low+encoded;
      result.v[j]=H((z&127u)|((z&2048u)<<4)|(exponent<<7));
   }
   return result;
}
template<int N,int Style>
__global__ void work(const H*__restrict__ x,H*__restrict__ y,Region*h,unsigned*flags,int rank,
                     int packets,int pace,int opening,int drain,int weight){
    int i=blockIdx.x,t=threadIdx.x,T=blockDim.x,nt=gridDim.x;
    U *seq=(U*)flags;
    U step=seq[i]+1;
    Word*fail=h->fault+rank;
    if(step>=(1ull<<44)){if(!t)announce(fail,step);return;}
    unsigned id=unsigned((step-1)%3)+1;
    int first=32*((packets/32)*i/nt),last=32*((packets/32)*(i+1)/nt);
    int seg=(last-first)/16,den=leg(N,weight,N);
    int lo=first+16*(seg*leg(rank,weight,N)/den);
    int hi=first+16*(seg*leg(rank+1,weight,N)/den);
    U *in=(U*)h[0].inputs[0],*extra=(U*)h[1].inputs[0];
    U *out=(U*)h[0].output,*tail=(U*)h[1].output;
    __syncthreads();
    if(!t){seq[i]=step;delay(i*pace);}
    __syncthreads();
    for(int j=first+t;j<last-hi+lo;j+=T){
        int k=j<lo?j:j+hi-lo;
        int index=k+rank*(WIDTH/8);
        post<Style>(in+index,extra+index,get(x,k),id,step);
    }
    __syncthreads();
    if(!t)delay(opening);
    if constexpr(Style&2)if(t<N&&t!=rank)wait_for(in+t*(WIDTH/8)+hi-1,id,fail);
    __syncthreads();
    for(int k=lo+t;k<hi;k+=T){
        U p[N];unsigned residue=0;
        #pragma unroll
        for(int r=0;r<N;r++){
            if(r==rank)continue;
            p[r]=load(in+k+r*(WIDTH/8));
            residue|=unsigned(!fresh(p[r],id))<<r;
        }
        U start=clock64();
        while(residue){
            if(clock64()-start>1500000000ull){announce(fail,id);break;}
            __nanosleep(62);
            #pragma unroll
            for(int r=0;r<N;r++)if(residue&(1u<<r)){
                p[r]=load(in+k+r*(WIDTH/8));
                if(fresh(p[r],id))residue&=~(1u<<r);
            }
        }
        float v[5]={};
        #pragma unroll
        for(int r=0;r<N;r++){
            Raw row=r==rank?get(x,k):decode(p[r],extra+k+r*(WIDTH/8),step,fail);
            #pragma unroll
            for(int j=0;j<5;j++)v[j]=__fadd_rn(v[j],__uint_as_float(unsigned(row.v[j])<<16));
        }
        Raw c;
        #pragma unroll
        for(int j=0;j<5;j++)c.v[j]=__bfloat16_as_ushort(__float2bfloat16_rn(v[j]));
        save(y,k,c);
        post<Style>(out+k,tail+k,c,id,step);
    }
    __syncthreads();
    if(!t)delay(drain);
    __syncthreads();
    for(int j=first+t;j<last-hi+lo;j+=T){
        int k=j<lo?j:j+hi-lo;
        U a=wait_for(out+k,id,fail);
        save(y,k,decode(a,tail+k,step,fail));
    }
}
template<int N>static inline int run(Strategy cfg,const void*x,void*y,Region*h,void*host,unsigned*seq,int rank,int rows,cudaStream_t st){
 if(!cfg.key||cfg.style<4)return ticket22::run<N>(cfg,x,y,h,host,seq,rank,rows,st);
 if(cfg.tiles<2||cfg.tiles>16||rows<4||rows>8||rank<0||rank>=N||cfg.weight<1||cfg.weight>2)return -1;
 #define FIVE23(S) case S+4:work<N,S><<<cfg.tiles,cfg.threads,0,st>>>((const H*)x,(H*)y,h,seq,rank,rows*1024,cfg.skew,cfg.initial,cfg.drain,cfg.weight);break
 switch(cfg.style){FIVE23(0);FIVE23(1);FIVE23(2);FIVE23(3);default:return -2;}
 #undef FIVE23
 return int(cudaPeekAtLastError());
}
}

