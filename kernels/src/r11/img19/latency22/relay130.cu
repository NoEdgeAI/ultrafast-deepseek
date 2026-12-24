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
__device__ __forceinline__ U seven71(
    U local,const U*base,const U*spill,int rank,int k,unsigned id,U step,Word*error){
    
    constexpr int S=WIDTH/8;
    U words[7];int slot[7];unsigned stale=0;
    #pragma unroll
    for(int i=0;i<7;i++)slot[i]=k+(i+(i>=rank))*S;
        asm volatile(
         "ld.relaxed.sys.global.u64 %0,[%7];\n"
         "ld.relaxed.sys.global.u64 %1,[%8];\n"
         "ld.relaxed.sys.global.u64 %2,[%9];\n"
         "ld.relaxed.sys.global.u64 %3,[%10];\n"
         "ld.relaxed.sys.global.u64 %4,[%11];\n"
         "ld.relaxed.sys.global.u64 %5,[%12];\n"
         "ld.relaxed.sys.global.u64 %6,[%13];\n"
        :"=l"(words[0]),"=l"(words[1]),"=l"(words[2]),"=l"(words[3]),"=l"(words[4]),"=l"(words[5]),"=l"(words[6])
        :"l"(base+slot[0]),"l"(base+slot[1]),"l"(base+slot[2]),"l"(base+slot[3]),"l"(base+slot[4]),"l"(base+slot[5]),"l"(base+slot[6]):"memory");
    #pragma unroll
    for(int i=0;i<7;i++)stale|=(!fresh(words[i],id))<<i;
    U start=clock64();
    while(stale){
        if(clock64()-start>1500000000ULL){announce(error,id);return 0;}
        __nanosleep(75);
        #pragma unroll
        for(int i=0;i<7;i++)if(stale&(1u<<i))words[i]=load(base+slot[i]);
        #pragma unroll
        for(int i=0;i<7;i++)if(fresh(words[i],id))stale&=~(1u<<i);
    }
    U a[8];
    #pragma unroll
    for(int i=0;i<7;i++)words[i]=decoded(words[i],spill+slot[i],step,error);
    #pragma unroll
    for(int i=0;i<8;i++){
        if(i==0)a[i]=rank==0?local:words[0];
        else if(i==7)a[i]=rank==7?local:words[6];
        else a[i]=rank==i?local:(rank<i?words[i-1]:words[i]);
    }
    return fsum<8>(a);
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
                       int n,int skew,int warm,int late,int weight,int g,const U*shared,int batch51,int order51,int mode130){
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

    const int local=hi-lo;
    if(mode130==0){
        for(int j=begin+t;j<end-local;j+=T){
            int k=(j<lo)?j:j+local,idx=k+rank*(WIDTH/8);
            write(in+idx,spill+idx,joint::part4<K>(x,shared,k),tag,step);
        }
        __syncthreads();
        if(!t)delay(warm);
        __syncthreads();
        for(int k=lo+t;k<hi;k+=T){
            U c=seven71(joint::part4<K>(x,shared,k),in,spill,rank,k,id,step,error);
            y[k]=c;write(out+k,splout+k,c,tag,step);
        }
    }else{
        // For mode 3 (two groups per row), 64 or 128 lanes own outputs.
        // Otherwise four sender warps and four reducers share the CTA.
        const int split=mode130==3?256-local:128;
        if(t<split){
            for(int j=begin+t;j<end-local;j+=split){
                int k=j<lo?j:j+local,idx=k+rank*(WIDTH/8);
                write(in+idx,spill+idx,joint::part4<K>(x,shared,k),tag,step);
            }
            if(mode130==2){
                delay(warm+2800);
                for(int j=begin+t;j<end-local;j+=128){
                    int k=j<lo?j:j+local;
                    U v=poll(out+k,id,error);
                    y[k]=decoded(v,splout+k,step,error);
                }
            }
        }else{
            delay(warm);
            for(int k=lo+(t-split);k<hi;k+=T-split){
                U c=seven71(joint::part4<K>(x,shared,k),in,spill,rank,k,id,step,error);
                y[k]=c;write(out+k,splout+k,c,tag,step);
            }
        }
    }
    if(mode130==2)return;
    __syncthreads();
    if(!t)delay(late);
    __syncthreads();
    pull51<3>(order51,begin,end,lo,hi,t,id,step,out,splout,y,error);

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
namespace stream130 {
struct Option130 { int groups,method,skew,start,late; };
__constant__ Option130 options130[35]={{1,0,1420,1050,390},{1,1,1090,1400,390},{1,1,1090,2200,390},{1,1,1090,2900,390},{1,1,1420,1400,390},{1,1,1420,2200,390},{1,1,1420,2900,390},{1,2,1090,1400,390},{1,2,1090,2200,390},{1,2,1090,2900,390},{1,2,1420,1400,390},{1,2,1420,2200,390},{1,2,1420,2900,390},{2,0,480,810,390},{2,0,480,1550,390},{2,0,705,810,390},{2,0,705,1550,390},{2,1,480,1400,390},{2,1,480,2200,390},{2,1,480,2900,390},{2,1,705,1400,390},{2,1,705,2200,390},{2,1,705,2900,390},{2,2,480,1400,390},{2,2,480,2200,390},{2,2,480,2900,390},{2,2,705,1400,390},{2,2,705,2200,390},{2,2,705,2900,390},{2,3,480,1400,390},{2,3,480,2200,390},{2,3,480,2900,390},{2,3,705,1400,390},{2,3,705,2200,390},{2,3,705,2900,390}};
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
 // Keep the launcher's original prefetch policy in fallback modes.
 const int flags=*test.enabled;
 const int route=flags&3;
 const int id130=flags>>4;
 if(unsigned(id130)>=35u)return;
 const Option130 opt=options130[id130];
 const int tile=rows*opt.groups;
 constexpr int batch51=3;
 constexpr int order51=K==6?2:1;
 if(blockIdx.x>=cover){
   if(!active||!((*active)&(K==6?2:1)))return;
   const int current=blockIdx.x-cover;
   const int blocks=gridDim.x-cover;
   if constexpr(K==0){
     if(history.enabled&&*history.enabled&&((*active)&4)){
       if((flags&4)&&rows==7){
         history.count=min(history.count,rows<=5?2:3);
         history.down=min(history.down,history.count);
       }else if((flags&8)&&rows==7){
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
    const int skew=opt.skew,warm=opt.start,drain=opt.late;
    const int ratio=2;
    ticket22::pass<8,0,K>((const U*)x,(U*)y,test.host,test.epoch,rank,rows*1280,
                  skew,warm,drain,ratio,tile,(const U*)shared,batch51,order51,opt.method);
   }
   return;
 }
 // No direct GPU paths in this library.

}
template<int K>inline int fire(const Vec*x,const Vec*s,Vec*y,Region*h,unsigned*q,int r,
     int bytes,cudaStream_t st,Plan p,WarmList a,int mode,int blocks,const int*active,
     ReadBook18 history,Control test){
 int n=bytes/10240,t=2*n;
 const int cover=std::max(std::max(t,p.send),test.peer_tiles);
 #define RUN22(V) batch<K,V><<<cover+blocks,256,0,st>>>(x,s,y,h,q,r,n,p.send,p.tuning,p.recv,a,mode,active,history,test,cover)
 if(p.algorithm==44){RUN22(4);}else if(p.algorithm==41){RUN22(1);}else return -3;
 #undef RUN22
 return int(cudaPeekAtLastError());
}
}
extern "C" int relay130(const Vec*x,const Vec*s,Vec*y,Region*h,unsigned*q,int r,
       int bytes,cudaStream_t st,Plan p,int k,const WarmList*a,int mode,int blocks,const int*active,
       const ReadBook18* history,const stream130::Control* c){
 if(!x||!y||!h||!q||!c||!c->enabled||!c->host||!c->epoch||!active||!a)return -90;
 if(bytes<40960||bytes>81920||bytes%10240||p.nr!=8||p.nw||p.send<2||p.send>12||r<0||r>=8||
   p.tuning<1||p.tuning>2||p.threads!=256||p.recv<1||p.recv>9000||blocks>1024||blocks<0)return -91;
 if(blocks>0&&(mode<1||mode>7||!admissible(*a)))return -92;
 if(c->peerSequence||c->peer_tiles||c->peer_style)return -138;
 if(!((k==0&&bytes>=40960)||(k==6&&bytes==81920)))return -139;
 if(k==6&&s)return stream130::fire<6>(x,s,y,h,q,r,bytes,st,p,*a,mode,blocks,active,ReadBook18{},*c);
 if(k==0&&!s){
   if(history&&!valid18(*history))return -95;
   return stream130::fire<0>(x,s,y,h,q,r,bytes,st,p,*a,mode,blocks,active,history?*history:ReadBook18{},*c);
 }
 return -96;
}
extern "C" int relayroom130(){return sizeof(Region);}
extern "C" int relaysize130(){return sizeof(stream130::Control);}


