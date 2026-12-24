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
template<int N,int Policy,int K>
__device__ __forceinline__ void pass(const U* __restrict__ x,U* __restrict__ y,Region*h,unsigned*q,int rank,
                       int n,int skew,int warm,int late,int weight,int g,const U*shared){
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
    for(int j=begin+t;j<end-hi+lo;j+=T){
        int k=j<lo?j:j+hi-lo;
        U v=poll(out+k,id,error);
        y[k]=decoded(v,splout+k,step,error);
    }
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
                          unsigned*seq,int rank,int n,int skew,int lead,int wait,int factor,int nt,const Vec*shared,Word*host_error){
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
 if(t<N&&t!=rank)arrive(&mine->enter[i*2][t],ticket,host_error);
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
 if(t<N&&t!=rank)arrive(&mine->enter[i*2+1][t],ticket,host_error);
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
namespace mail22 {
using sweep22::delay;
using sweep22::Strategy;
using direct22::View;
constexpr int BASE=8192;
static_assert(WIDTH==2*BASE*sizeof(U));
template<int N,int Policy,int K>
__device__ __forceinline__ void scatter(const U*__restrict__ x,U*__restrict__ y,View space,
                         unsigned*counter,int rank,int n,int skew,int warm,int late,int factor,int tiles,const U*shared,Word*host_error){
 int i=blockIdx.x,t=threadIdx.x,T=blockDim.x;
 U* seq=(U*)counter;
 U step=seq[i]+1;
 Region*mine=space.p[rank];Word*err=host_error;
 if(step>=(1ULL<<56)){if(!t)announce(err,step);return;}
 const unsigned id=unsigned((step-1)%127)+1;
 U stamp=ticket22::stamp(id);
 int first=16*(n/16*i/tiles),last=16*(n/16*(i+1)/tiles);
 int len=(last-first)/16,den=leg(N,factor,N);
 // An owner can receive at most half of a stripe, even with two ranks.
 // ceil(640/tiles)/2 rounded up to 16-word segments, <= 5,376 total.
 int base=i*((((640+tiles-1)/tiles)+1)/2*16);
 int start[N+1];
 #pragma unroll
 for(int j=0;j<=N;j++)start[j]=first+16*(len*leg(j,factor,N)/den);
 int lo=start[rank],hi=start[rank+1];

 __syncthreads();
 if(!t){seq[i]=step;delay(skew*i);}
 __syncthreads();
 for(int v=first+t;v<last-hi+lo;v+=T){
    int k=v<lo?v:v+hi-lo;
    int dest=0;
    #pragma unroll
    for(int j=1;j<N;j++)dest+=k>=start[j];
    U*place=(U*)space.p[dest]->inputs[rank]+base+(k-start[dest]);
    ticket22::write(place,place+BASE,joint::part4<K>(x,shared,k),stamp,step);
 }
 __syncthreads();
 if(!t && warm)delay(warm);
 if constexpr(Policy&1)if(t<N&&t!=rank)
    ticket22::poll((U*)mine->inputs[t]+base+hi-lo-1,id,err);
 __syncthreads();
 for(int k=lo+t;k<hi;k+=T){
    U value[N];unsigned again=0;
    int off=base+k-lo;
    #pragma unroll
    for(int j=0;j<N;j++){
       if(j==rank){value[j]=joint::part4<K>(x,shared,k);continue;}
       value[j]=sweep22::load((U*)mine->inputs[j]+off);
       again|=(!ticket22::fresh(value[j],id))<<j;
    }
    U since=clock64();
    while(again){
       if(clock64()-since>1500000000ULL){announce(err,step);break;}
       __nanosleep(42);
       #pragma unroll
       for(int j=0;j<N;j++)if(again&(1u<<j)){
         value[j]=sweep22::load((U*)mine->inputs[j]+off);
         if(ticket22::fresh(value[j],id))again&=~(1u<<j);
       }
    }
    #pragma unroll
    for(int j=0;j<N;j++)if(j!=rank)
        value[j]=ticket22::decoded(value[j],(U*)mine->inputs[j]+BASE+off,step,err);
    U sum=ticket22::fsum<N>(value);y[k]=sum;
    #pragma unroll
    for(int j=0;j<N;j++)if(j!=rank){
       // The local-input row on each owner is unused and holds output escapes.
       ticket22::write(((U*)space.p[j]->output)+k,(U*)space.p[j]->inputs[j]+k,sum,stamp,step);
    }
 }
 __syncthreads();
 if(!t && late)delay(late);
 if constexpr(Policy&2)if(t<N&&t!=rank)
     ticket22::poll(((U*)mine->output)+start[t+1]-1,id,err);
 __syncthreads();
 for(int v=first+t;v<last-hi+lo;v+=T){
    int k=v<lo?v:v+hi-lo;
    U a=ticket22::poll(((U*)mine->output)+k,id,err);
    y[k]=ticket22::decoded(a,(U*)mine->inputs[rank]+k,step,err);
 }
}

}
__device__ __forceinline__ void active25(const WarmList& list,int pos,int n,const ReadBook18& b,int skip){
    __shared__ volatile unsigned used18[256];
    unsigned x=0;
    const int stride=n*256*16;
    int j=(pos*256+threadIdx.x)*16;
    // First load the same gate, shared FFN projections, and two scale arrays.
    #pragma unroll 1
    for(int i=skip;i<list.count-list.unused;i++){
        int end=list.span[i].bytes;
        auto p=list.span[i].address;
        #pragma unroll 1
        while(j<end){x^=hint16(p+j,7);j+=stride;}
        j-=end;
    }
    #pragma unroll 1
    for(int slot=0;slot<b.count;slot++){
        const unsigned saved=unsigned(b.order[slot]);
        const unsigned e=saved<384u?saved:0u;
        const auto* p=b.up+e*1638400u;
        #pragma unroll 1
        while(j<1638400){x^=hint16(p+j,7);j+=stride;}
        j-=1638400;
        if(slot<b.down){
            const auto* q=b.dn+e*819200u;
            // The final 32 zero columns are skipped in the real down kernel.
            #pragma unroll 1
            while(j<737280){x^=hint16(q+j,7);j+=stride;}
            j-=737280;
        }
    }
    used18[threadIdx.x]=x;
}

__device__ __forceinline__ void queue26(const WarmList& a,int mode,int block,int blocks,bool extras,int rows,int flags) {
    __shared__ volatile unsigned used[256];
    unsigned witness=0;
    const int stride=mode==1?128:mode==2?64:mode==5?128:mode==7?16:32;
    int j=(block*blockDim.x+threadIdx.x)*stride;
    const int inc=blocks*blockDim.x*stride;
    // The cumulative index is a byte coordinate in a logical concatenation.
    // Every access lies in a single, 128-byte aligned tensor span.
    int nt=a.count-(extras?0:a.unused);
    #pragma unroll 1
    for(int q=0;q<nt;q++){
        // Skip Q-B and, only in the five-row special case, WO-A.
        if((flags&64)&&a.count>=2&&a.span[0].bytes==5120*1792&&a.span[1].bytes==1280*4096&&
             (q==1||(rows==5&&q==4&&a.span[q].bytes==1024*4096)))continue;
        const int length=a.span[q].bytes;
        const auto *p=a.span[q].address;
        #pragma unroll 1
        while(j<length){witness^=hint16(p+j,mode);j+=inc;}
        j-=length;
    }
    if(mode>=5)used[threadIdx.x]=witness;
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
 const int policy=*(test.enabled);
 const int flags=(rows!=4 && (policy&3)==1)?0:policy;
 const int route=flags&3;
 constexpr int tile=4;
 if(blockIdx.x>=cover){
   if(!active||!((*active)&(K==6?2:1)))return;
   const int current=blockIdx.x-cover;
   const int blocks=gridDim.x-cover;
   if constexpr(K==0){
     if(history.enabled&&*history.enabled&&((*active)&4)){
       int skip=0;
       if((flags&15)==14&&!(rows==5&&(flags&64))){
         // A signature nested in the optional peer-only profile. Skip only
         // immutable spans. Expert offsets and past route reads do not change.
         if(table.count-table.unused>=5 && table.span[0].bytes==384*5120*2 &&
            table.span[1].bytes==576*5120 && table.span[2].bytes==288*5120)
              skip=(rows==8?2:3);
       }else if((flags&12)==12){
         skip=0;
       }else if(flags&4){
         history.count=min(history.count,rows<=5?2:3);
         history.down=min(history.down,history.count);
       }else if(flags&8){
         history.count=min(history.count,1);
         history.down=0;
       }
       active25(table,current,blocks,history,skip);
       return;
     }
   }
   if constexpr(K==6)queue26(table,mode,current,blocks,((*active)&4)!=0,rows,flags);
   else warm16(table,mode,current,blocks,((*active)&4)!=0);
   return;
 }
 if(!route){
   if(blockIdx.x<nstripe)
     joint::plain22<8,Style,K>(x,shared,y,legacy,sequence,rank,rows*640,nstripe,weight,pause);
   return;
 }
 if(route==1){
   if(blockIdx.x<tile){
    const int skew=3000/tile;
    const int ratio=tile<=4?2:1;
    ticket22::pass<8,0,K>((const U*)x,(U*)y,test.host,test.epoch,rank,rows*1280,
                  skew,1100,850,ratio,tile,(const U*)shared);
   }
   return;
 }
 if(route==2&&test.peerSequence&&blockIdx.x<test.peer_tiles){
     #define DIRECT22(S) case S: direct22::exchange<8,S,K>(x,y,test.peers,test.peerSequence,rank,rows*640,test.peer_pace,0,0,test.peer_weight,test.peer_tiles,shared,test.host->fault+rank);break
     
     #define MAIL22(S) case S+4:mail22::scatter<8,S,K>((const U*)x,(U*)y,test.peers,test.peerSequence,rank,rows*1280,test.peer_pace,0,0,test.peer_weight,test.peer_tiles,(const U*)shared,test.host->fault+rank);break
     switch(test.peer_style){
       DIRECT22(0);DIRECT22(1);DIRECT22(2);DIRECT22(3);
       MAIL22(0);MAIL22(1);MAIL22(2);MAIL22(3);
     }
     #undef MAIL22
     #undef DIRECT22
 }
}
template<int K>inline int fire(const Vec*x,const Vec*s,Vec*y,Region*h,unsigned*q,int r,
     int bytes,cudaStream_t st,Plan p,WarmList a,int mode,int blocks,const int*active,
     ReadBook18 history,Control test){
 int n=bytes/10240,t=n==4?4:0;
 const int cover=std::max(std::max(t,p.send),test.peer_tiles);
 #define RUN22(V) batch<K,V><<<cover+blocks,256,0,st>>>(x,s,y,h,q,r,n,p.send,p.tuning,p.recv,a,mode,active,history,test,cover)
 if(p.algorithm==44){RUN22(4);}else if(p.algorithm==41){RUN22(1);}else return -3;
 #undef RUN22
 return int(cudaPeekAtLastError());
}
}
extern "C" int measured22(const Vec*x,const Vec*s,Vec*y,Region*h,unsigned*q,int r,
       int bytes,cudaStream_t st,Plan p,int k,const WarmList*a,int mode,int blocks,const int*active,
       const ReadBook18* history,const combo22::Control* c){
 if(!x||!y||!h||!q||!c||!c->enabled||!c->host||!c->epoch||!active||!a)return -90;
 if(bytes<40960||bytes>81920||bytes%10240||p.nr!=8||p.nw||p.send<2||p.send>12||r<0||r>=8||
   p.tuning<1||p.tuning>2||p.threads!=256||p.recv<1||p.recv>9000||blocks>1024||blocks<0)return -91;
 if(blocks>0&&(mode<1||mode>7||!admissible(*a)))return -92;
 if(c->peerSequence){
    if(c->peer_tiles<1||c->peer_tiles>16||c->peer_weight<1||c->peer_weight>2||c->peer_style<0||c->peer_style>7||c->peer_pace<0||c->peer_pace>5000)return -93;
    for(int j=0;j<8;j++)if(!c->peers.p[j])return -94;
 }
 if(k==6&&s)return combo22::fire<6>(x,s,y,h,q,r,bytes,st,p,*a,mode,blocks,active,ReadBook18{},*c);
 if(k==0&&!s){
   if(history&&!valid18(*history))return -95;
   return combo22::fire<0>(x,s,y,h,q,r,bytes,st,p,*a,mode,blocks,active,history?*history:ReadBook18{},*c);
 }
 return -96;
}
extern "C" int room22(){return sizeof(Region);}
extern "C" int window22(){return sizeof(combo22::Control);}


#include "span26.cuh"
