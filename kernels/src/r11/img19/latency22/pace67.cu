#include <string>
// Run one bounded isolated profile against the exact deployed entrypoints.
#include "combined.cuh"
namespace ticket22 {

__device__ __forceinline__ unsigned pack63(unsigned x, unsigned&bad){
    const unsigned z=(x&0x7fff7fffu)-0x30003000u;
    bad|=(z|(z+0x00800080u))&0xe000e000u;
    const unsigned q=z|((x>>2)&0x20002000u);
    return (q&0x3fffu)|((q&0x3fff0000u)>>2);
}
__device__ __forceinline__ unsigned unpack63(unsigned x){
    const unsigned p=(x&0x3fff)|((x<<2)&0x3fff0000u);
    const unsigned mask=(((p&0x1f801f80u)+0x00800080u)&0x20002000u)>>13;
    return ((p&0x1fff1fffu)+0x30003000u-mask*0x4f80u)|((p&0x20002000u)<<2);
}
template<bool full>__device__ __forceinline__ void send63(U*cell,U*extra,U x,U tag,U step){
    if constexpr(full){
        unsigned bad=0;
        unsigned a=pack63((unsigned)x,bad),b=pack63((unsigned)(x>>32),bad);
        if(!bad){put(cell,tag|U(a)|(U(b)<<28));return;}
    }
    write(cell,extra,x,tag,step);
}
template<bool full>__device__ __forceinline__ U expand63(U x,const U*extra,U step,Word*err){
    if constexpr(full){
        if(!(x&FLAG))return U(unpack63((unsigned)x))|(U(unpack63((unsigned)(x>>28)))<<32);
    }
    return decoded(x,extra,step,err);
}
template<int method>__device__ __forceinline__ U remote63(
    U local,const U*base,const U*spill,int rank,int k,unsigned id,U step,Word*error){
    constexpr bool Pair=(method&1)!=0;
    constexpr int S=WIDTH/8;
    U words[7];int slot[7];unsigned stale=0;
    #pragma unroll
    for(int i=0;i<7;i++)slot[i]=k+(i+(i>=rank))*S;
    if constexpr((method&2)!=0){
        // Empty local slot omitted. The seven values still arrive in rank order.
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
    }else{
        #pragma unroll
        for(int i=0;i<7;i++)words[i]=load(base+slot[i]);
    }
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
    for(int i=0;i<7;i++)words[i]=expand63<Pair>(words[i],spill+slot[i],step,error);
    #pragma unroll
    for(int i=0;i<8;i++){
        if(i==0)a[i]=rank==0?local:words[0];
        else if(i==7)a[i]=rank==7?local:words[6];
        else a[i]=rank==i?local:(rank<i?words[i-1]:words[i]);
    }
    return fsum<8>(a);
}
template<int B,bool Pair>__device__ __forceinline__ void pull63(int order,int begin,int end,int lo,int hi,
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
            int k=kk[a];if(k>=0)y[k]=expand63<Pair>(words[a],splout+k,step,error);
        }
    }
}

}

namespace bench63 {
using namespace ticket22;
using sweep22::delay;
template<int K,int Method>
__global__ __launch_bounds__(256,1) void probe(const U*x,const U*shared,U*y,Region*h,U*seq,int rank,int m,
    int g,int gap,int warm,int late,WarmList table,int mode,const int*active,ReadBook18 history,int order){
    const int i=blockIdx.x,t=threadIdx.x,T=blockDim.x;
    if(i>=g){
        if(!active||!((*active)&(K==6?2:1)))return;
        const int blocks=gridDim.x-g;
        if constexpr(K==0)if(history.enabled&&*history.enabled&&((*active)&4)){
            history_read(table,i-g,blocks,history);
            return;
        }
        warm16(table,mode,i-g,blocks,((*active)&4)!=0);
        return;
    }
    U step=seq[i]+1;
    if(step>=(1ULL<<56)){if(!t)announce(h->fault+rank,step);return;}
    const unsigned id=unsigned((step-1)%127)+1;
    const U tag=stamp(id);
    const int packets=m*80;
    const int begin=(packets*i/g)*16,end=(packets*(i+1)/g)*16;
    const int span=(end-begin)/16,den=leg(8,2,8);
    const int lo=begin+16*(span*leg(rank,2,8)/den);
    const int hi=begin+16*(span*leg(rank+1,2,8)/den);
    Word*error=h->fault+rank;
    U*in=(U*)h->inputs[0],*spill=(U*)h[1].inputs[0];
    U*out=(U*)h->output,*splout=(U*)h[1].output;
    constexpr bool Pair=(Method>=0)&&((Method&1)!=0);
    __syncthreads();
    if(!t){seq[i]=step;delay(i*gap);}
    __syncthreads();
    for(int j=begin+t;j<end-hi+lo;j+=T){
        int a=(j<lo)?j:j+hi-lo,loc=a+rank*(WIDTH/8);
        send63<Pair>(in+loc,spill+loc,joint::part4<K>(x,shared,a),tag,step);
    }
    __syncthreads();
    if(!t)delay(warm);
    __syncthreads();
    for(int k=lo+t;k<hi;k+=T){
        U c;
        if constexpr(Method<0){
                    U a[8];unsigned redo=0;
        #pragma unroll
        for(int r=0;r<8;r++){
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
            for(int j=0;j<8;j++)if(redo&(1u<<j)){
                a[j]=load(in+j*(WIDTH/8)+k);
                if(fresh(a[j],id))redo&=~(1u<<j);
            }
        }
        #pragma unroll
        for(int r=0;r<8;r++)if(r!=rank){
            int index=k+r*(WIDTH/8);
            a[r]=decoded(a[r],spill+index,step,error);
        }
 c=fsum<8>(a);
        }else c=remote63<Method>(joint::part4<K>(x,shared,k),in,spill,rank,k,id,step,error);
        y[k]=c;send63<Pair>(out+k,splout+k,c,tag,step);
    }
    __syncthreads();
    if(!t)delay(late);
    __syncthreads();
    if(K==0&&m==4)pull63<5,Pair>(order,begin,end,lo,hi,t,id,step,out,splout,y,error);
    else pull63<3,Pair>(order,begin,end,lo,hi,t,id,step,out,splout,y,error);
}
template<int K>
int run(int code,const Vec*x,const Vec*s,Vec*y,int r,int m,cudaStream_t st,
        WarmList a,int mode,int blocks,const int*active,ReadBook18 history,combo22::Control test){
    static constexpr int times[][3]={
       {1420,1050,390},
       {1230,740,390},
       {1230,740,710},
       {1230,740,1030},
       {1230,1030,390},
       {1230,1030,710},
       {1230,1030,1030},
       {1230,1320,390},
       {1230,1320,710},
       {1230,1320,1030},
       {1350,740,390},
       {1350,740,710},
       {1350,740,1030},
       {1350,1030,390},
       {1350,1030,710},
       {1350,1030,1030},
       {1350,1320,390},
       {1350,1320,710},
       {1350,1320,1030},
       {1420,740,390},
       {1420,740,710},
       {1420,740,1030},
       {1420,1030,390},
       {1420,1030,710},
       {1420,1030,1030},
       {1420,1320,390},
       {1420,1320,710},
       {1420,1320,1030},
       {1480,740,390},
       {1480,740,710},
       {1480,740,1030},
       {1480,1030,390},
       {1480,1030,710},
       {1480,1030,1030},
       {1480,1320,390},
       {1480,1320,710},
       {1480,1320,1030},
       {1530,740,390},
       {1530,740,710},
       {1530,740,1030},
       {1530,1030,390},
       {1530,1030,710},
       {1530,1030,1030},
       {1530,1320,390},
       {1530,1320,710},
       {1530,1320,1030},
       {1620,740,390},
       {1620,740,710},
       {1620,740,1030},
       {1620,1030,390},
       {1620,1030,710},
       {1620,1030,1030},
       {1620,1320,390},
       {1620,1320,710},
       {1620,1320,1030},
       {1750,740,390},
       {1750,740,710},
       {1750,740,1030},
       {1750,1030,390},
       {1750,1030,710},
       {1750,1030,1030},
       {1750,1320,390},
       {1750,1320,710},
       {1750,1320,1030},
       {2000,740,390},
       {2000,740,710},
       {2000,740,1030},
       {2000,1030,390},
       {2000,1030,710},
       {2000,1030,1030},
       {2000,1320,390},
       {2000,1320,710},
       {2000,1320,1030}
    };
    if(code<0||code>=int(sizeof(times)/sizeof(times[0])))return -85;
    probe<K,2><<<m+blocks,256,0,st>>>((const U*)x,(const U*)s,(U*)y,test.host,(U*)test.epoch,r,m,m,
                times[code][0],times[code][1],times[code][2],a,mode,active,history,K==6?2:1);
    return int(cudaPeekAtLastError());
}
}

#include "arena22.cuh"
#include <unistd.h>
#include <dlfcn.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <algorithm>
#include <vector>
#include <sys/mman.h>
#include <sched.h>
namespace verify22 {
using H=unsigned short;
constexpr int EXTRA=3, LIMIT=12, ST=EXTRA*2+LIMIT,M=8*5120,LANE=5120;
constexpr int SECTION=21*1024*1024,SETS=6;
#define CK22(expr) do{int e_=int(expr);if(e_!=0){std::fprintf(stderr,"device error %d, at %d\n",e_,__LINE__);std::exit(3);}}while(0)
struct Trial{
 cudaStream_t stream;
 cudaGraph_t graph;
 cudaGraphExec_t exec;
 H *x,*s,*result;
 unsigned *seq,*errors;
 int *flag;
 unsigned char *bank;
 U *clock;
 Region *mapped;combo22::Control state;
};
__device__ inline H value(unsigned seed,unsigned rank,unsigned loc){
 unsigned v=seed+rank*0x91850311u+loc*2280175421u;
 v=(v^(v>>17))*0xbb25e811u;v=v^(v>>13);
 if((v&511)==0)return 0;
 if((v&2047)==1)return H(0x8001u);
 if((v&1023)==2)return H((v&0x807fu)|(unsigned(82)<<7));
 return H((v&0x807f)|((104+((v>>9)%32))<<7));
}
__global__ void fill(H*x,H*s,H*r,unsigned rnk,unsigned seed,int k,int n){
 const int t=threadIdx.x+blockIdx.x*blockDim.x;
 const int stride=gridDim.x*blockDim.x;
 for(int i=t;i<(k?k:1)*n;i+=stride)x[i]=value(seed,rnk,i);
 for(int i=t;i<n;i+=stride){s[i]=value(seed^6199023u,rnk,i);r[i]=0xffffu;}
}
__device__ inline float from16(unsigned x){return __uint_as_float(x<<16);}
template<int K>__global__ void verify(const H* y,unsigned seed,int n,unsigned*err){
 int wrong=0;
 for(int i=threadIdx.x+blockIdx.x*blockDim.x;i<n;i+=blockDim.x*gridDim.x){
   float global=0.f;
   #pragma unroll 1
   for(int r=0;r<8;r++){
      float local=0.f;
      if constexpr(K==0)local=from16(value(seed,r,i));
      else{
         int row=i/LANE,col=i%LANE;
         #pragma unroll
         for(int j=0;j<6;j++)local=__fadd_rn(local,from16(value(seed,r,(row*6+j)*LANE+col)));
         auto reduced=__float2bfloat16_rn(local);
         auto side=__ushort_as_bfloat16(value(seed^6199023u,r,i));
         local=__bfloat162float(__hadd(side,reduced));
      }
      global=__fadd_rn(global,local);
   }
   wrong+=y[i]!=__bfloat16_as_ushort(__float2bfloat16_rn(global));
 }
 if(wrong)atomicAdd(err,wrong);
}
__global__ void timing(U *p){*p=sweep22::ns();}
__global__ void gap(int dt){sweep22::delay(dt);}
__global__ void consume(WarmList list,ReadBook18 book,int k){
 const int pos=blockIdx.x;
 if(!k){book.count=2;book.down=2;history_read(list,pos,gridDim.x,book);}
 else warm16(list,7,pos,gridDim.x,true);
}
void pin(int i){
 cpu_set_t mask;CPU_ZERO(&mask);CPU_SET(i,&mask);
 if(sched_setaffinity(0,sizeof(mask),&mask))std::exit(7);
}
void live(){if(access("halt",F_OK)==0||access("../stop",F_OK)==0||access("../../pause",F_OK)==0)std::exit(5);}
struct Native {
 using history=int(*)(const Vec*,const Vec*,Vec*,Region*,unsigned*,int,int,cudaStream_t,Plan,int,const WarmList*,int,int,const int*,const ReadBook18*);
 using warm=int(*)(const Vec*,const Vec*,Vec*,Region*,unsigned*,int,int,cudaStream_t,Plan,int,const WarmList*,int,int,const int*);
 history first;
 warm second;
 Native(){
   void *a=dlopen("../../../vr18vk4/vllm_sm80/distributed/librecent.so",RTLD_NOW|RTLD_LOCAL);
   void *b=dlopen("../../../vr18vk4/vllm_sm80/distributed/libselect.so",RTLD_NOW|RTLD_LOCAL);
   assert(a&&b);
   first=(history)dlsym(a,"anticipate18");second=(warm)dlsym(b,"anticipate16b");
   assert(first&&second);
 }
};
Plan chosen(int m,int k){
 if(m==4)return {8,0,3,4700,256,44,1};
 if(m==5)return {8,0,4,4700,256,44,2};
 if(m==6)return {8,0,6,3200,256,44,2};
 if(m==7&&k==0)return {8,0,8,1,256,41,1};
 if(m==8&&k==6)return {8,0,8,3900,256,44,2};
 return {8,0,8,3200,256,44,2};
}
WarmList loadlist(int k,int m,unsigned char* d,int active){
 WarmList z{};
 int used=0;
 auto add=[&](int bytes){if(!active)bytes=256;z.span[z.count++]={d+used,bytes,0};used+=bytes;};
 if(!k){
    add(384*5120*2);add(5120*576);add(288*5120);add(5120*576/32);add(288*5120/32);
 }else{
    add(5120*1792);add(1280*4096);
    if(m<=5){add(5120*1792/32);add(1280*4096/32);}
    if(m==5){add(1024*4096);z.unused=1;}
 }
 assert(used<=SECTION&&admissible(z));return z;
}
void run(int mode,int reps,unsigned seed,int affinity){
 int world=0;CK22(cudaGetDeviceCount(&world));assert(world==8);
 const bool peer=std::getenv("P102_ISOLATED_PEER_CHECK")!=nullptr;
 if(peer)std::exit(32);
 void*handle43=dlopen("./libcombo22.so",RTLD_NOW|RTLD_LOCAL);
 if(!handle43)std::exit(33);
 auto baseline=(decltype(&measured22))dlsym(handle43,"measured22");
 if(!baseline)std::exit(34);
 void*candidate57=dlopen("./librelay57.so",RTLD_NOW|RTLD_LOCAL);
 if(!candidate57)std::exit(55);
 auto altered57=(decltype(&measured22))dlsym(candidate57,"relay57");
 if(!altered57)std::exit(56);
 arena22::Mapping window[8];
 if(peer)for(int i=0;i<8;i++)window[i].setup(i,8,sizeof(Region),true);
 Native stock;Trial t[8]{};
 size_t bytes=11*sizeof(Region);
 auto mem=(Region*)mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_SHARED,-1,0);
 assert(mem!=MAP_FAILED);
 madvise(mem,bytes,MADV_NOHUGEPAGE);
 for(int r=0;r<8;r++){
   pin(affinity==1?112:(affinity==2||r<2?18:112));
   for(int z=0;z<3;z++)std::memset(mem[z].inputs[r],0,WIDTH);
   std::memset(&mem[3+r],0,sizeof(Region));
 }
 pin(112);
 for(int i=0;i<3;i++){
   std::memset(mem+i,0,offsetof(Region,inputs));std::memset(mem[i].output,0,WIDTH);
 }
 pin(18);
 CK22(cudaHostRegister(mem,bytes,cudaHostRegisterMapped|cudaHostRegisterPortable));
 constexpr int items=ST*M;
 for(int r=0;r<8;r++){
    live();auto &q=t[r];CK22(cudaSetDevice(r));size_t free,total;
    CK22(cudaMemGetInfo(&free,&total));
    if(free<(mode?(300ull<<20):(127ull<<20)))std::exit(9);
    CK22(cudaStreamCreateWithFlags(&q.stream,cudaStreamNonBlocking));
    CK22(cudaHostGetDevicePointer((void**)&q.mapped,mem,0));
    CK22(cudaMalloc(&q.x,items*6*2));CK22(cudaMalloc(&q.s,items*2));CK22(cudaMalloc(&q.result,items*2));
    CK22(cudaMalloc(&q.errors,4));CK22(cudaMalloc(&q.clock,16));
    CK22(cudaMalloc(&q.seq,1024));CK22(cudaMemset(q.seq,0,1024));
    CK22(cudaMalloc(&q.flag,128));
    std::vector<int> flags(32);flags[1]=mode?7:0;flags[2]=mode?1:0;
    for(int i=0;i<5;i++)flags[8+i]=i;
    CK22(cudaMemcpy(q.flag,flags.data(),128,cudaMemcpyHostToDevice));
    if(mode){CK22(cudaMalloc(&q.bank,SETS*SECTION));CK22(cudaMemset(q.bank,0x35+r,SETS*SECTION));}
    else q.bank=(unsigned char*)q.x;
    auto &spec=q.state;spec.host=q.mapped+1;spec.enabled=q.flag;
    spec.epoch=q.seq+64;spec.peerSequence=nullptr;
    for(int j=0;j<8;j++)spec.peers.p[j]=nullptr;
    spec.peer_tiles=0;spec.peer_pace=0;spec.peer_style=0;spec.peer_weight=0;
    if(peer)CK22(cudaMemset(spec.peers.p[r],0,sizeof(Region)));
    CK22(cudaDeviceSynchronize());
    size_t after;CK22(cudaMemGetInfo(&after,&total));
    std::fprintf(stderr,"context %d %zu %zu\n",r,free>>20,after>>20);
    if(after<(119ull<<20))std::exit(9);
 }
 puts("world,rows,skew,rep,mode,k,prefetch,median_us,max_us,min_us,checks");
 std::mt19937 gen(seed);std::vector<int> jobs;
 for(int k:{0,6})for(int b=4;b<=8;b++)for(int s:{0,1550,3500,6900})jobs.push_back((k*10+b)*10000+s);
 std::shuffle(jobs.begin(),jobs.end(),gen);
 for(int job:jobs){
   int k=job/100000,m=job/10000%10,skew=job%10000;
   int n=m*5120;Plan plan=chosen(m,k);
   if(k==6&&m!=8)continue;
   const bool measured57=(m==4||m==7||k==6);
   if(std::getenv("FOCUS63")&&m!=4)continue;
   std::vector<int> groups{-1,0};for(int i=1;i<73;i++)groups.push_back(i);
   std::shuffle(groups.begin(),groups.end(),gen);
   const unsigned fixed43=gen();
   const char* pick=std::getenv("P102_LAYOUTS43");
   for(int impl:groups){
     if(pick&&impl>0){
       const std::string arg=std::string(",")+pick+",";
       if(arg.find(std::string(",")+std::to_string(impl)+",")==std::string::npos)continue;
     }
     live();
     for(int r=0;r<8;r++){
        CK22(cudaSetDevice(r));auto&q=t[r];auto s=q.stream;
        int blocks=mode?(k?(m<=5?96:64):(m==7?96:128)):0;
        CK22(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        for(int step=0;step<ST;step++){
           const Vec* x=(const Vec*)(q.x+n*step*(k?k:1));
           const Vec* shared=k?(const Vec*)(q.s+n*step):nullptr;
           Vec* result=(Vec*)(q.result+n*step);
           unsigned char* bank=q.bank+(mode?(step%SETS)*SECTION:0);
           WarmList table=loadlist(k,m,bank,mode);
           auto u=bank+(mode?8494080:0);
           ReadBook18 pre{u,u+(mode?8192000:0),q.flag+8,q.flag+2,m<=5?4:5,m<=5?4:5};
           if(step==EXTRA)timing<<<1,1,0,s>>>(q.clock);
           if(skew)gap<<<1,1,0,s>>>((step*5+1)%8==r?skew:0);
           if(impl==-1){
             auto stock63=measured57?altered57:baseline;
             CK22(stock63(x,shared,result,q.mapped,q.seq,r,n*2,s,plan,k,&table,7,blocks,q.flag+1,k?nullptr:&pre,&q.state));
           }else if(k){
             CK22(bench63::run<6>(impl,x,shared,result,r,m,s,table,7,blocks,q.flag+1,ReadBook18{},q.state));
           }else{
             CK22(bench63::run<0>(impl,x,shared,result,r,m,s,table,7,blocks,q.flag+1,pre,q.state));
           }
           if(mode==2)consume<<<128,256,0,s>>>(table,pre,k);
           if(step==EXTRA+LIMIT-1)timing<<<1,1,0,s>>>(q.clock+1);
        }
        CK22(cudaGetLastError());CK22(cudaStreamEndCapture(s,&q.graph));
        CK22(cudaGraphInstantiate(&q.exec,q.graph,0));CK22(cudaGraphUpload(q.exec,s));CK22(cudaStreamSynchronize(s));
     }
     std::vector<int> measures{impl};
     // No cross-width epoch reuse in this standalone benchmark.
     std::memset(mem,0,bytes);
     for(int r=0;r<8;r++){
        CK22(cudaSetDevice(r));auto &q=t[r];
        CK22(cudaMemset(q.seq,0,1024));if(peer)CK22(cudaMemset(q.state.peers.p[r],0,sizeof(Region)));
        CK22(cudaDeviceSynchronize());
     }
     for(int rep=-2;rep<reps;rep++){
       std::shuffle(measures.begin(),measures.end(),gen);
       for(int mask:measures){
          live();int chose=1;
          const unsigned key=fixed43+unsigned(41+rep)*9139u;
          for(int r=0;r<8;r++){
             CK22(cudaSetDevice(r));auto &q=t[r];
             CK22(cudaMemcpyAsync(q.flag,&chose,sizeof(int),cudaMemcpyHostToDevice,q.stream));
             CK22(cudaMemsetAsync(q.errors,0,4,q.stream));
             fill<<<256,256,0,q.stream>>>(q.x,q.s,q.result,r,key,k,n*ST);
          }
          for(int r=0;r<8;r++){
             CK22(cudaSetDevice(r));CK22(cudaGraphLaunch(t[r].exec,t[r].stream));
          }
          for(int r=0;r<8;r++){
             CK22(cudaSetDevice(r));auto &q=t[r];
             if(k==6)verify<6><<<768,256,0,q.stream>>>(q.result,key,n*ST,q.errors);
             else verify<0><<<768,256,0,q.stream>>>(q.result,key,n*ST,q.errors);
          }
          std::vector<double> times;
          for(int r=0;r<8;r++){
             CK22(cudaSetDevice(r));auto&q=t[r];
             CK22(cudaGetLastError());CK22(cudaStreamSynchronize(q.stream));
             unsigned count;U span[2];CK22(cudaMemcpy(&count,q.errors,4,cudaMemcpyDeviceToHost));
             CK22(cudaMemcpy(span,q.clock,16,cudaMemcpyDeviceToHost));
             U peerFault=0;if(peer)CK22(cudaMemcpy(&peerFault,&q.state.peers.p[r]->fault[r].v,8,cudaMemcpyDefault));
             if(count||mem[0].fault[r].v||mem[1].fault[r].v||peerFault||span[1]<=span[0]){
                std::fprintf(stderr,"bad word or timeout rank %d k %d m %d mode %d errors=%u\n",r,k,m,mask,count);std::exit(12);
             }
             times.push_back((span[1]-span[0])*.001/LIMIT);
          }
          std::sort(times.begin(),times.end());
          if(rep>=0)std::printf("8,%d,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%d\n",m,skew,rep,mask,k,mode,
                  .5*(times[3]+times[4]),times.back(),times[0],n*ST*8);
       }
       std::fflush(stdout);
     }
     for(int r=0;r<8;r++){CK22(cudaSetDevice(r));CK22(cudaGraphExecDestroy(t[r].exec));CK22(cudaGraphDestroy(t[r].graph));}
   }
 }
 for(int r=0;r<8;r++){
    auto &q=t[r];CK22(cudaSetDevice(r));CK22(cudaStreamDestroy(q.stream));
    CK22(cudaFree(q.x));CK22(cudaFree(q.s));CK22(cudaFree(q.result));CK22(cudaFree(q.errors));
    CK22(cudaFree(q.clock));CK22(cudaFree(q.seq));CK22(cudaFree(q.flag));if(mode)CK22(cudaFree(q.bank));
 }
 CK22(cudaHostUnregister(mem));munmap(mem,bytes);
 if(peer)for(int i=7;i>=0;i--)window[i].release();
}
}
int main(int argc,char**argv){
 if(argc!=6||!std::getenv("AUTHORIZED_IDLE_BENCHMARK")||std::atoi(argv[1])!=8)return 2;
 int phase=atoi(argv[2]),reps=atoi(argv[3]),seed=atoi(argv[4]),numa=atoi(argv[5]);
 if(phase<0||phase>2||reps<1||reps>48||seed<=0||numa<0||numa>2)return 2;
 try{verify22::run(phase,reps,seed,numa);return 0;}
 catch(const std::exception&){return 4;}
}
