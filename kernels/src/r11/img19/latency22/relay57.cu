#pragma once
#include "joint.cu"
#include "read18.cuh"
namespace sweep22 {
using H=unsigned short;
__device__ __forceinline__ U ns(){
 U y;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(y));return y;
}
__device__ __forceinline__ void delay(unsigned n){
 if(n){U t=ns();while(ns()-t<n){__nanosleep(60);}}
}
__device__ __forceinline__ U load(const U*p){
 U a;asm volatile("ld.relaxed.sys.global.u64 %0, [%1];":"=l"(a):"l"(p):"memory");return a;
}
__device__ __forceinline__ void put(U*p,U x){
 asm volatile("st.relaxed.sys.global.u64 [%1], %0;"::"l"(x),"l"(p):"memory");
}
struct Strategy {int key,tiles,threads,style,skew,initial,drain,weight;};
}
namespace joint {
template<int N,int Style,int K>
__device__ __forceinline__ void plain22(const Vec* __restrict__ x,const Vec* __restrict__ shared,
       Vec* __restrict__ y,Region* h,unsigned* sequence,int rank,int n,int ntile,int weight,int tweak){
    U* times=nullptr;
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
        if constexpr(K==0)buf[pos]=x[pos];else buf[pos]=combine<K>(x,shared,pos);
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
        Vec val;
        if constexpr(K==0)val=reduce_all<N>(x,h,rank,j);
        else val=reduce_local<N,K>(x,shared,h,rank,j);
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
template<int K>__device__ __forceinline__ U part4(const U*x,const U*shared,int offset){
 if constexpr(K==0)return x[offset];
 const int row=offset/1280,col=offset%1280;
 U v[6];
 #pragma unroll
 for(int a=0;a<6;a++)v[a]=x[1280*(6*row+a)+col];
 U result=0;
 #pragma unroll
 for(int i=0;i<4;i++){
   float sum=0.f;
   #pragma unroll
   for(int j=0;j<6;j++)sum=__fadd_rn(sum,__uint_as_float(unsigned(v[j]>>(i*16))<<16));
   result|=U(__bfloat16_as_ushort(__float2bfloat16_rn(sum)))<<(i*16);
 }
 U value=shared[offset],out=0;
 #pragma unroll
 for(int i=0;i<2;i++)reinterpret_cast<__nv_bfloat162*>(&out)[i]=
    __hadd2(reinterpret_cast<__nv_bfloat162*>(&value)[i],reinterpret_cast<__nv_bfloat162*>(&result)[i]);
 return out;
}
template<int K>__device__ __forceinline__ Vec part8(const Vec*x,const Vec*shared,int i){
 if constexpr(K==0)return x[i];
 return combine<K>(x,shared,i);
}
}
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
template<int B>__device__ __forceinline__ void pull51(int order,int begin,int end,int lo,int hi,
    int t,unsigned id,U step,U*out,U*splout,U*y,Word*error){

    // Issue all loads in a block before polling the stale subset.
    // Full-epoch spill validation remains in decoded().
    const int length=end-hi+lo-begin;
    const int n=(length+255)>>8;
    #pragma unroll 1
    for(int j=0;j<n;j+=B){
        int kk[B];U words[B];unsigned pending=0u;
        #pragma unroll
        for(int a=0;a<B;a++){
            int piece=j+a;
            int bucket=order==1?n-1-piece:order==2?(piece+1==n?0:piece+1):piece;
            int loc=t+bucket*256;
            int off=begin+loc;
            kk[a]=(piece>=n||loc<0||loc>=length)?-1:(off<lo?off:off+hi-lo);
            words[a]=kk[a]<0?0:load(out+kk[a]);
        }
        #pragma unroll
        for(int a=0;a<B;a++)
            if(kk[a]>=0&&!fresh(words[a],id))pending|=1u<<a;
        const U stamp=clock64();
        while(pending){
            if(clock64()-stamp>1500000000ULL){announce(error,id);break;}
            __nanosleep(78);
            #pragma unroll
            for(int a=0;a<B;a++)
                if(pending&(1u<<a))words[a]=load(out+kk[a]);
            #pragma unroll
            for(int a=0;a<B;a++)
                if(fresh(words[a],id))pending&=~(1u<<a);
        }
        #pragma unroll
        for(int a=0;a<B;a++){
            int k=kk[a];if(k>=0)y[k]=decoded(words[a],splout+k,step,error);
        }
    }
}
template<int N,int Policy,int K>
__device__ __forceinline__ void pass(const U* __restrict__ x,U* __restrict__ y,Region*h,unsigned*q,int rank,
                       int n,int skew,int warm,int late,int weight,int g,const U*shared,int batch51,int order51){
    const int i=blockIdx.x,t=threadIdx.x,T=blockDim.x;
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
       write(in+idx,spill+idx,joint::part4<K>(x,shared,k),tag,step);
    }
    __syncthreads();
    if(!t)delay(warm);
    if constexpr(Policy&1)if(t<N&&t!=rank)poll(in+t*(WIDTH/8)+hi-1,id,error);
    __syncthreads();
    for(int k=lo+t;k<hi;k+=T){
        U a[N];unsigned redo=0;
        #pragma unroll
        for(int r=0;r<N;r++){
            if(r==rank){a[r]=joint::part4<K>(x,shared,k);continue;}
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

    #define FETCH51(B) pull51<B>(order51,begin,end,lo,hi,t,id,step,out,splout,y,error)
    if(batch51==2){FETCH51(2);}
    else if(batch51==3){FETCH51(3);}
    else if(batch51==4){FETCH51(4);}
    else if(batch51==5){FETCH51(5);}
    else{
        for(int j=begin+t;j<end-hi+lo;j+=T){
            int k=j<lo?j:j+hi-lo;
            U v=poll(out+k,id,error);
            y[k]=decoded(v,splout+k,step,error);
        }
    }
    #undef FETCH51
}

}
namespace direct22 {
using sweep22::Strategy;
using sweep22::delay;
struct View {Region *p[8];};
static_assert(sizeof(View)==8*sizeof(void*));
template<int N>
__device__ __forceinline__ Vec combine(const Vec(&x)[N]){
 Vec v;
 #pragma unroll
 for(int j=0;j<8;j++){
    float sum=0;
    #pragma unroll
    for(int r=0;r<N;r++)sum=__fadd_rn(sum,__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&x[r])[j]));
    reinterpret_cast<__nv_bfloat16*>(&v)[j]=__float2bfloat16_rn(sum);
 }
 return v;
}
template<int N,int Push,int K>
__device__ __forceinline__ void exchange(const Vec*__restrict__ x,Vec*__restrict__ y,View view,
                          unsigned*seq,int rank,int n,int skew,int lead,int wait,int factor,int nt,const Vec*shared){
 int t=threadIdx.x,i=blockIdx.x,T=blockDim.x;
 int first=8*((n/8)*i/nt),last=8*((n/8)*(i+1)/nt);
 int q=(last-first)/8,den=leg(N,factor,N);
 int lo=first+8*(q*leg(rank,factor,N)/den);
 int hi=first+8*(q*leg(rank+1,factor,N)/den);
 unsigned id=seq[i]+1;
 U ticket=(U(id)<<32)|n;
 auto*mine=view.p[rank];
 int begin[N+1];
 #pragma unroll
 for(int r=0;r<=N;r++)begin[r]=first+8*(q*leg(r,factor,N)/den);
 __syncthreads();
 if(!t){seq[i]=id;delay(skew*i);}
 __syncthreads();
 if constexpr(Push&1){
    // Every input word is sent exactly once, directly into the receiver's
    // own slot. All owners consume contributions in ascending rank order.
    for(int j=first+t;j<last-hi+lo;j+=T){
        const int k=j<lo?j:j+hi-lo;
        int r=0;
        #pragma unroll
        for(int a=1;a<N;a++)r+=k>=begin[a];
        reinterpret_cast<Vec*>(view.p[r]->inputs[rank])[k]=joint::part8<K>(x,shared,k);
    }
 }else{
    Vec *own=reinterpret_cast<Vec*>(mine->inputs[rank]);
    for(int j=first+t;j<last-hi+lo;j+=T){
        const int k=j<lo?j:j+hi-lo;own[k]=joint::part8<K>(x,shared,k);
    }
 }
 __syncthreads();
 if(t<N&&t!=rank)announce(&view.p[t]->enter[i*2][rank],ticket);
 if(!t&&lead)delay(lead);
 if(t<N&&t!=rank)arrive(&mine->enter[i*2][t],ticket,mine->fault+rank);
 __syncthreads();
 for(int k=lo+t;k<hi;k+=T){
    Vec parts[N];
    #pragma unroll
    for(int r=0;r<N;r++){
        auto src=(Push&1)?mine:view.p[r];
        parts[r]=r==rank?joint::part8<K>(x,shared,k):reinterpret_cast<const Vec*>(src->inputs[r])[k];
    }
    Vec merged=combine<N>(parts);y[k]=merged;
    if constexpr(Push&2){
        #pragma unroll
        for(int r=0;r<N;r++)if(r!=rank)reinterpret_cast<Vec*>(view.p[r]->output)[k]=merged;
    }else reinterpret_cast<Vec*>(mine->output)[k]=merged;
 }
 __syncthreads();
 if(t<N&&t!=rank)announce(&view.p[t]->enter[i*2+1][rank],ticket);
 if(!t&&wait)delay(wait);
 if(t<N&&t!=rank)arrive(&mine->enter[i*2+1][t],ticket,mine->fault+rank);
 __syncthreads();
 for(int j=first+t;j<last-hi+lo;j+=T){
    const int k=j<lo?j:j+hi-lo;
    if constexpr(Push&2)y[k]=reinterpret_cast<Vec*>(mine->output)[k];
    else{
       int r=0;
       #pragma unroll
       for(int a=1;a<N;a++)r+=k>=begin[a];
       y[k]=reinterpret_cast<Vec*>(view.p[r]->output)[k];
    }
 }
}

}
namespace combo22 {
struct Control {
  Region* host;
  unsigned* epoch;
  const int* enabled;
  direct22::View peers;
  unsigned* peerSequence;
  int peer_style,peer_tiles,peer_pace,peer_weight;
};
static_assert(sizeof(Control)==112);
template<int K,int Style>
__global__ __launch_bounds__(256,1) void batch(const Vec*x,const Vec*shared,Vec*y,Region*legacy,unsigned*sequence,int rank,int rows,
                         int nstripe,int weight,int pause,WarmList table,int mode,
                         const int*active,ReadBook18 history,Control test,int cover){
 // The trial with every row count slowed M5..8. Keep those on the
 // inherited full-precision path, including prefetch depth. A peer trial
 // still has one independent plan for every width.
 const int flags=*test.enabled;
 const int route=flags&3;
 const int tile=rows;
 const int batch51=(K==0&&rows==4)?5:3;
 constexpr int order51=K==6?2:1;
 constexpr int wait51=0;
 if(blockIdx.x>=cover){
   if(!active||!((*active)&(K==6?2:1)))return;
   const int current=blockIdx.x-cover;
   const int blocks=gridDim.x-cover;
   if constexpr(K==0){
     if(history.enabled&&*history.enabled&&((*active)&4)){
       if(flags&4){
         history.count=min(history.count,rows<=5?2:3);
         history.down=min(history.down,history.count);
       }else if(flags&8){
         history.count=min(history.count,1);
         history.down=0;
       }
       history_read(table,current,blocks,history);
       return;
     }
   }
   warm16(table,mode,current,blocks,((*active)&4)!=0);return;
 }
 if(!route){
   if(blockIdx.x<nstripe)
     joint::plain22<8,Style,K>(x,shared,y,legacy,sequence,rank,rows*640,nstripe,weight,pause);
   return;
 }
 if(route==1){
   if(blockIdx.x<tile){
    int skew=750,warm=1100,drain=850;
    if(wait51==1){skew=600;warm=700;drain=450;}
    if(wait51==2){skew=750;warm=1550;drain=1350;}
    if(wait51==3){skew=360;warm=1200;drain=1350;}
    if(tile>rows)skew/=2;
    const int ratio=2;
    ticket22::pass<8,0,K>((const U*)x,(U*)y,test.host,test.epoch,rank,rows*1280,
                  skew,warm,drain,ratio,tile,(const U*)shared,batch51,order51);
   }
   return;
 }
 // No direct GPU paths in this library.

}
template<int K>inline int fire(const Vec*x,const Vec*s,Vec*y,Region*h,unsigned*q,int r,
     int bytes,cudaStream_t st,Plan p,WarmList a,int mode,int blocks,const int*active,
     ReadBook18 history,Control test){
 int n=bytes/10240,t=n;
 const int cover=std::max(std::max(t,p.send),test.peer_tiles);
 #define RUN22(V) batch<K,V><<<cover+blocks,256,0,st>>>(x,s,y,h,q,r,n,p.send,p.tuning,p.recv,a,mode,active,history,test,cover)
 if(p.algorithm==44){RUN22(4);}else if(p.algorithm==41){RUN22(1);}else return -3;
 #undef RUN22
 return int(cudaPeekAtLastError());
}
}
extern "C" int relay57(const Vec*x,const Vec*s,Vec*y,Region*h,unsigned*q,int r,
       int bytes,cudaStream_t st,Plan p,int k,const WarmList*a,int mode,int blocks,const int*active,
       const ReadBook18* history,const combo22::Control* c){
 if(!x||!y||!h||!q||!c||!c->enabled||!c->host||!c->epoch||!active||!a)return -90;
 if(bytes<40960||bytes>81920||bytes%10240||p.nr!=8||p.nw||p.send<2||p.send>12||r<0||r>=8||
   p.tuning<1||p.tuning>2||p.threads!=256||p.recv<1||p.recv>9000||blocks>1024||blocks<0)return -91;
 if(blocks>0&&(mode<1||mode>7||!admissible(*a)))return -92;
 if(c->peerSequence||c->peer_tiles||c->peer_style)return -138;
 if(!((k==0&&(bytes==40960||bytes==71680))||(k==6&&bytes==81920)))return -139;
 if(k==6&&s)return combo22::fire<6>(x,s,y,h,q,r,bytes,st,p,*a,mode,blocks,active,ReadBook18{},*c);
 if(k==0&&!s){
   if(history&&!valid18(*history))return -95;
   return combo22::fire<0>(x,s,y,h,q,r,bytes,st,p,*a,mode,blocks,active,history?*history:ReadBook18{},*c);
 }
 return -96;
}
extern "C" int relayroom57(){return sizeof(Region);}
extern "C" int relaysize57(){return sizeof(combo22::Control);}


namespace ffn57 {
__device__ __forceinline__ int pos(int k,int m){int tile=k/(32*m);return ((k/32)-tile*m)*1280+tile*32+(k&31);}

template<int B>__device__ __forceinline__ void gather54(int order,int begin,int end,int lo,int hi,
    int t,unsigned id,U step,U*in54,U*splout,U*out,Word*error,int m){

    // Issue all loads in a block before polling the stale subset.
    // Full-epoch spill validation remains in decoded().
    const int length=end-hi+lo-begin;
    const int n=(length+255)>>8;
    #pragma unroll 1
    for(int j=0;j<n;j+=B){
        int kk[B];U words[B];unsigned pending=0u;
        #pragma unroll
        for(int a=0;a<B;a++){
            int piece=j+a;
            int bucket=order==1?n-1-piece:order==2?(piece+1==n?0:piece+1):piece;
            int loc=t+bucket*256;
            int off=begin+loc;
            kk[a]=(piece>=n||loc<0||loc>=length)?-1:(off<lo?off:off+hi-lo);
            words[a]=kk[a]<0?0:sweep22::load(in54+kk[a]);
        }
        #pragma unroll
        for(int a=0;a<B;a++)
            if(kk[a]>=0&&!ticket22::fresh(words[a],id))pending|=1u<<a;
        const U stamp=clock64();
        while(pending){
            if(clock64()-stamp>1500000000ULL){announce(error,step);break;}
            __nanosleep(78);
            #pragma unroll
            for(int a=0;a<B;a++)
                if(pending&(1u<<a))words[a]=sweep22::load(in54+kk[a]);
            #pragma unroll
            for(int a=0;a<B;a++)
                if(ticket22::fresh(words[a],id))pending&=~(1u<<a);
        }
        #pragma unroll
        for(int a=0;a<B;a++){
            int k=kk[a];if(k>=0)out[pos(k,m)]=ticket22::decoded(words[a],splout+k,step,error);
        }
    }
}
__global__ void issued54(const U*__restrict__ local,U*__restrict__ out,Region*h,U*seq,int rank,int m,int bands,int ratio,int gap,
                       WarmList table,const int*active,int mode){
 constexpr int batch=2,order=1,after=320;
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

 __syncthreads();if(!t)sweep22::delay(after);__syncthreads();
 #define OUT54(B) gather54<B>(order,base,end,lo,hi,t,id,step,(U*)h->output,(U*)h[1].output,out,fault,m)
 if(batch==2){OUT54(2);}else if(batch==3){OUT54(3);}else{OUT54(5);}
 #undef OUT54
}

}
extern "C" int column57(const U*local,U*y,Region*host,U*epoch,int rank,int m,
                    const WarmList*list,const int*enable,int mode,int blocks,cudaStream_t st){
 if(!local||!y||!host||!epoch||!list||!enable||(m!=4&&m!=6)||rank<0||rank>7)return -201;
 if(mode<1||mode>7||blocks<1||blocks>512||!admissible(*list))return -202;
 const int bands=m==4?8:6;
 ffn57::issued54<<<bands+blocks,256,0,st>>>(local,y,host,epoch,rank,m,bands,2,m==6?333:0,*list,enable,mode);
 return int(cudaPeekAtLastError());
}
