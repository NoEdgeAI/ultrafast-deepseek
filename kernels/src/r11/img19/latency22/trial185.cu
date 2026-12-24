#include <string>
// Run one bounded isolated profile against the exact deployed entrypoints.
#include "combined.cuh"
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
#include <cmath>
#include "select185.cuh"
namespace verify22 {
using H=unsigned short;
constexpr int EXTRA=3, LIMIT=12, ST=EXTRA*2+LIMIT,M=8*5120,LANE=5120;
constexpr int SECTION=21*1024*1024,SETS=4;
#define CK22(expr) do{int e_=int(expr);if(e_!=0){std::fprintf(stderr,"device error %d, at %d\n",e_,__LINE__);std::exit(3);}}while(0)

constexpr int K146=1024,SZ146=5120*1024;
__device__ __forceinline__ unsigned mix146(unsigned z){
   z^=z>>16;z*=0x7feb352du;z^=z>>15;z*=0x846ca68bu;return z^(z>>16);
}
__global__ void prepare146(H*in,unsigned char*w,unsigned char*sc,unsigned seed){
   int x=threadIdx.x+blockIdx.x*blockDim.x,step=blockDim.x*gridDim.x;
   for(int i=x;i<ST*8*K146;i+=step){
       unsigned q=mix146(i+seed);
       in[i]=!(q&31u)?0:((q&0x807fu)|((115+(q>>17)%15)<<7));
   }
   for(int i=x;i<SETS*SZ146;i+=step){
      unsigned v=mix146(i*8813u+seed);
      w[i]=(v&0x80u)|(v%123);
   }
   for(int i=x;i<SETS*SZ146/32;i+=step){
      int tile=i/(32*16),p=(i/16)%32;
      sc[i]=113+(mix146((tile/2)*2549u+p*77u+seed)%13);
   }
}
__global__ void check146(const H*x,const H*base,const H*y,const H*ref,int count,unsigned*failed){
   unsigned errors=0;
   for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=blockDim.x*gridDim.x){
      errors+=x[i]!=base[i];
      errors+=y[i]!=ref[i];
   }
   if(errors)atomicAdd(failed,errors);
}
using OB146=int(*)(const void*,const void*,const void*,void*,int,int,int,int,cudaStream_t);
struct Trial{
 H *gold,*ref;
 U *epochs;unsigned *ready;
 unsigned char *weight,*scale;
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
 if((v&7)==0)return H(((v&32u)?0x8000u:0u)|((v>>8)&0x7fffu));
 if((v&7)==1)return H((v&0x807fu)|(((v&8)?159u:92u)<<7));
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
 if(!k){clean185(list,pos,gridDim.x,book);}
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
 void*next71=dlopen("./librelay71.so",RTLD_NOW|RTLD_LOCAL);
 if(!next71)std::exit(57);
 auto final71=(decltype(&measured22))dlsym(next71,"relay71");
 if(!final71)std::exit(58);
 arena22::Mapping window[8];
 if(peer)for(int i=0;i<8;i++)window[i].setup(i,8,sizeof(Region),true);
 Native stock;Trial t[8]{};
 auto dense=(OB146)dlsym(dlopen("../dense68/librange68.so",RTLD_NOW|RTLD_LOCAL),"matrix68");
 if(!dense||mode==0)std::exit(62);
 using F176=int(*)(const void*,const void*,const void*,void*,void*,Region*,U*,unsigned*,const WarmList*,const ReadBook18*,int,int,int,cudaStream_t);
 auto*link=dlopen("./libattach176.so",RTLD_NOW|RTLD_LOCAL);
 assert(link);
 auto fuse=(F176)dlsym(link,"forecast176");
 auto room=(int(*)())dlsym(link,"room176");
 assert(room&&fuse&&room()==sizeof(Region)&&sizeof(U)==8);
 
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
    if(free<(mode?(510ull<<20):(127ull<<20))){
       fprintf(stderr,"insufficient headroom %d %zu MiB\n",r,free>>20);
       std::exit(9);
    }
    CK22(cudaStreamCreateWithFlags(&q.stream,cudaStreamNonBlocking));
    CK22(cudaHostGetDevicePointer((void**)&q.mapped,mem,0));
    CK22(cudaMalloc(&q.x,items*2));CK22(cudaMalloc(&q.s,items*2));CK22(cudaMalloc(&q.result,items*2));
    CK22(cudaMalloc(&q.errors,4));CK22(cudaMalloc(&q.clock,16));
    CK22(cudaMalloc(&q.weight,SZ146*SETS));CK22(cudaMalloc(&q.scale,SZ146*SETS/32));
    CK22(cudaMalloc(&q.gold,items*2));CK22(cudaMalloc(&q.ref,items*2));
    CK22(cudaMalloc(&q.epochs,160*8));CK22(cudaMalloc(&q.ready,40*4));
    prepare146<<<1536,256,0,q.stream>>>(q.s,q.weight,q.scale,seed+7984327u*r);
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
    if(after<(384ull<<20))std::exit(9);
 }
 puts("world,rows,skew,rep,mode,k,prefetch,median_us,max_us,min_us,checks");
 std::mt19937 gen(seed);std::vector<int> jobs;
 for(int k:{0})for(int b=4;b<=6;b++)for(int s:{0,1550,3500,6900})jobs.push_back((k*10+b)*10000+s);
 std::shuffle(jobs.begin(),jobs.end(),gen);
 for(int job:jobs){
   int k=job/100000,m=job/10000%10,skew=job%10000;
   int n=m*5120;Plan plan=chosen(m,k);

   std::vector<float> sum(n*ST);
   std::vector<H> out(n*ST);
   for(int r=0;r<8;r++){
     auto&q=t[r];CK22(cudaSetDevice(r));
     for(int i=0;i<ST;i++){
       CK22(dense(q.s+i*m*K146,q.weight+(i%SETS)*SZ146,q.scale+(i%SETS)*(SZ146/32),q.gold+i*n,m,K146,5120,58,q.stream));
     }
     CK22(cudaStreamSynchronize(q.stream));
     CK22(cudaMemcpy(out.data(),q.gold,n*ST*2,cudaMemcpyDeviceToHost));
     unsigned nz=0;
     for(int i=0;i<n*ST;i++){
       union{float f;unsigned v;} p{};p.v=unsigned(out[i])<<16;
       assert(std::isfinite(p.f));sum[i]+=p.f;nz+=p.f!=0;
     }
     assert(nz>n*ST/2);
   }
   for(int i=0;i<n*ST;i++){
      union{float f;unsigned v;} p{};p.f=sum[i];
      out[i]=H((p.v+0x7fffu+((p.v>>16)&1u))>>16);
   }
   for(int r=0;r<8;r++){
      CK22(cudaSetDevice(r));CK22(cudaMemcpy(t[r].ref,out.data(),n*ST*2,cudaMemcpyHostToDevice));
   }

   const struct Rule185{int thin,last,warm,wait,pace,late,batch;} params[]={
     {0,0,128,700,1050,620,0},
     {0,0,64,700,1050,620,0},
     {0,0,96,700,1050,620,0},
     {0,0,160,700,1050,620,0},
     {0,0,192,700,1050,620,0},
     {0,0,256,700,1050,620,0},
     {0,1,64,700,1050,620,0},
     {0,1,96,700,1050,620,0},
     {0,1,128,700,1050,620,0},
     {0,1,160,700,1050,620,0},
     {0,1,192,700,1050,620,0},
     {0,1,256,700,1050,620,0},
     {1,0,64,700,1050,620,0},
     {1,0,96,700,1050,620,0},
     {1,0,128,700,1050,620,0},
     {1,0,160,700,1050,620,0},
     {1,0,192,700,1050,620,0},
     {1,0,256,700,1050,620,0},
     {1,1,64,700,1050,620,0},
     {1,1,96,700,1050,620,0},
     {1,1,128,700,1050,620,0},
     {1,1,160,700,1050,620,0},
     {1,1,192,700,1050,620,0},
     {1,1,256,700,1050,620,0},
     {0,0,128,0,0,0,0},
     {0,0,128,320,620,220,0},
     {0,0,128,450,820,390,0},
     {0,0,128,540,940,420,0},
     {0,0,128,570,1050,360,0},
     {0,0,128,620,1150,550,0},
     {0,0,128,375,1250,340,0},
     {0,0,128,440,1450,360,0},
     {0,0,128,850,1300,650,0},
     {0,0,128,900,1700,720,0},
     {0,0,128,1100,2000,920,0},
     {0,0,128,1250,1900,1120,0},
     {0,0,128,920,1250,0,0},
     {0,0,128,780,580,770,0},
     {0,1,128,0,0,0,0},
     {0,1,128,320,620,220,0},
     {0,1,128,450,820,390,0},
     {0,1,128,540,940,420,0},
     {0,1,128,570,1050,360,0},
     {0,1,128,620,1150,550,0},
     {0,1,128,375,1250,340,0},
     {0,1,128,440,1450,360,0},
     {0,1,128,850,1300,650,0},
     {0,1,128,900,1700,720,0},
     {0,1,128,1100,2000,920,0},
     {0,1,128,1250,1900,1120,0},
     {0,1,128,920,1250,0,0},
     {0,1,128,780,580,770,0},
     {1,1,128,0,0,0,0},
     {1,1,128,320,620,220,0},
     {1,1,128,450,820,390,0},
     {1,1,128,540,940,420,0},
     {1,1,128,570,1050,360,0},
     {1,1,128,620,1150,550,0},
     {1,1,128,375,1250,340,0},
     {1,1,128,440,1450,360,0},
     {1,1,128,850,1300,650,0},
     {1,1,128,900,1700,720,0},
     {1,1,128,1100,2000,920,0},
     {1,1,128,1250,1900,1120,0},
     {1,1,128,920,1250,0,0},
     {1,1,128,780,580,770,0},
     {0,0,128,700,1050,620,2},
     {0,0,128,700,1050,620,3},
     {0,0,128,700,1050,620,4},
     {0,0,128,700,1050,620,5},
     {0,1,128,700,1050,620,2},
     {0,1,128,700,1050,620,3},
     {0,1,128,700,1050,620,4},
     {0,1,128,700,1050,620,5},
     {1,0,128,700,1050,620,2},
     {1,0,128,700,1050,620,3},
     {1,0,128,700,1050,620,4},
     {1,0,128,700,1050,620,5},
     {1,1,128,700,1050,620,2},
     {1,1,128,700,1050,620,3},
     {1,1,128,700,1050,620,4},
     {1,1,128,700,1050,620,5}
   };
   std::vector<int> groups;
   for(size_t v=0;v<sizeof(params)/sizeof(params[0]);v++)groups.push_back(int(v));
   std::shuffle(groups.begin(),groups.end(),gen);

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


           Vec* result=(Vec*)(q.result+n*step);
           unsigned char* bank=q.bank+(mode?(step%SETS)*SECTION:0);
           WarmList table=loadlist(k,m,bank,mode);
           auto u=bank+(mode?8494080:0);
           ReadBook18 pre{u,u+(mode?8192000:0),q.flag+8,q.flag+2,5,5};
           if(step==EXTRA)timing<<<1,1,0,s>>>(q.clock);
           if(skew)gap<<<1,1,0,s>>>((step*5+1)%8==r?skew:0);

           auto* data=q.s+step*m*K146;auto*w=q.weight+(step%SETS)*SZ146;auto*sc=q.scale+(step%SETS)*(SZ146/32);
           WarmList hot{};
           hot.count=1;
           hot.span[0]={w,SZ146,0};
           consume<<<48,256,0,s>>>(hot,pre,1);
           auto* raw=q.x+step*n;
           if(impl==0){
                CK22(fuse(data,w,sc,raw,result,q.mapped+1,q.epochs,q.ready,&table,&pre,r,m,blocks,s));
           }else{
                Rule185 p=params[impl];
                at185::State cfg{q.epochs,q.ready,(U*)result,q.mapped+1,r,160+(p.last?m:0),p.wait,p.pace,p.late,p.warm};
                #define LAUNCH185(X,Y) if(p.thin==X&&p.batch==Y)at185::layer<8,1024,58,X,Y><<<160+m+p.warm,256,0,s>>>( \
                    (const __nv_bfloat16*)data,(const uint4*)w,sc,(__nv_bfloat16*)raw,m,5120,cfg,table,pre)
                #define SET185(X) LAUNCH185(X,0);LAUNCH185(X,2);LAUNCH185(X,3);LAUNCH185(X,4);LAUNCH185(X,5)
                SET185(0);SET185(1);
                #undef SET185
                #undef LAUNCH185
           }
           if(mode==2)consume<<<128,256,0,s>>>(table,pre,k);
           if(step==EXTRA+LIMIT-1)timing<<<1,1,0,s>>>(q.clock+1);
        }
        CK22(cudaGetLastError());CK22(cudaStreamEndCapture(s,&q.graph));
        CK22(cudaGraphInstantiate(&q.exec,q.graph,0));CK22(cudaGraphUpload(q.exec,s));CK22(cudaStreamSynchronize(s));
     }
     const U base=0ull;
     const U steps=18;
     std::vector<int> measures{impl};
     // No cross-width epoch reuse in this standalone benchmark.
     std::memset(mem,0,bytes);
     for(int r=0;r<8;r++){
        CK22(cudaSetDevice(r));auto &q=t[r];
        U a[160]={};unsigned b[40]={};
        for(int i=0;i<m;i++)a[i]=base;
        b[0]=unsigned(160*base);
        CK22(cudaMemcpy(q.ready,b,sizeof(b),cudaMemcpyHostToDevice));CK22(cudaMemcpy(q.epochs,a,sizeof(a),cudaMemcpyHostToDevice));
        CK22(cudaMemset(q.seq,0,1024));if(peer)CK22(cudaMemset(q.state.peers.p[r],0,sizeof(Region)));
        CK22(cudaDeviceSynchronize());
     }
     for(int rep=-2;rep<reps;rep++){
       std::shuffle(measures.begin(),measures.end(),gen);
       for(int mask:measures){
          live();int chose=1;

          for(int r=0;r<8;r++){
             CK22(cudaSetDevice(r));auto &q=t[r];
             CK22(cudaMemcpyAsync(q.flag,&chose,sizeof(int),cudaMemcpyHostToDevice,q.stream));
             CK22(cudaMemsetAsync(q.errors,0,4,q.stream));
             CK22(cudaMemsetAsync(q.x,0xff,n*ST*2,q.stream));
             CK22(cudaMemsetAsync(q.result,0xff,n*ST*2,q.stream));
          }
          for(int r=0;r<8;r++){
             CK22(cudaSetDevice(r));CK22(cudaGraphLaunch(t[r].exec,t[r].stream));
          }
          for(int r=0;r<8;r++){
             CK22(cudaSetDevice(r));auto &q=t[r];
             check146<<<768,256,0,q.stream>>>(q.x,q.gold,q.result,q.ref,n*ST,q.errors);
          }
          std::vector<double> times;
          for(int r=0;r<8;r++){
             CK22(cudaSetDevice(r));auto&q=t[r];
             CK22(cudaGetLastError());CK22(cudaStreamSynchronize(q.stream));
             unsigned count;U span[2];CK22(cudaMemcpy(&count,q.errors,4,cudaMemcpyDeviceToHost));
             CK22(cudaMemcpy(span,q.clock,16,cudaMemcpyDeviceToHost));
             {
                U a[160];unsigned b[40];CK22(cudaMemcpy(a,q.epochs,160*8,cudaMemcpyDeviceToHost));
                CK22(cudaMemcpy(b,q.ready,40*4,cudaMemcpyDeviceToHost));
                for(int i=0;i<m;i++)if(a[i]!=base+U((rep+3)*steps))count++;
                if(b[0]!=unsigned(160*(base+steps*(rep+3))))count++;
                for(int i=m;i<160;i++)if(a[i])count++;
                for(int i=1;i<40;i++)if(b[i])count++;
             }
             U peerFault=0;if(peer)CK22(cudaMemcpy(&peerFault,&q.state.peers.p[r]->fault[r].v,8,cudaMemcpyDefault));
             if(count||mem[0].fault[r].v||mem[1].fault[r].v||peerFault||span[1]<=span[0]){
                std::fprintf(stderr,"bad word or timeout rank %d k %d m %d mode %d errors=%u\n",r,k,m,mask,count);std::exit(12);
             }
             times.push_back((span[1]-span[0])*.001/LIMIT);
          }
          std::sort(times.begin(),times.end());
          if(rep>=0)std::printf("8,%d,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%d\n",m,skew,rep,mask,k,mode,
                  .5*(times[3]+times[4]),times.back(),times[0],n*ST*16);
       }
       std::fflush(stdout);
     }
     for(int r=0;r<8;r++){CK22(cudaSetDevice(r));CK22(cudaGraphExecDestroy(t[r].exec));CK22(cudaGraphDestroy(t[r].graph));}
   }
 }
 for(int r=0;r<8;r++){
    auto &q=t[r];CK22(cudaSetDevice(r));CK22(cudaStreamDestroy(q.stream));
    CK22(cudaFree(q.x));CK22(cudaFree(q.s));CK22(cudaFree(q.result));CK22(cudaFree(q.errors));
    CK22(cudaFree(q.weight));CK22(cudaFree(q.scale));CK22(cudaFree(q.gold));CK22(cudaFree(q.ref));
    CK22(cudaFree(q.epochs));CK22(cudaFree(q.ready));CK22(cudaFree(q.clock));CK22(cudaFree(q.seq));CK22(cudaFree(q.flag));if(mode)CK22(cudaFree(q.bank));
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
