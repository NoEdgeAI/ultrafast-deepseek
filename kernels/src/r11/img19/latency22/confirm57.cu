// A separate bounded device test. Engine input data are synthetic and the
// installed K4 libraries are opened read-only. Several expert counts and
// groupings share each captured graph. All output words go to the oracle.
#include "combined.cuh"
#include "../experts22/finishmoe22.cuh"
#include <numeric>
#include <algorithm>
#include <random>
#include <string>
#include <vector>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <unistd.h>
#include <sys/mman.h>
#include <sched.h>
#include <dlfcn.h>
namespace ffn22 {
using H=unsigned short;
constexpr int D=5120,K=320,WIDTH_W=K*D/2,WIDTH_S=K*D/32;
constexpr int WARM=2,N=9,ST=WARM*2+N;
constexpr int SCRATCH=2*1024*1024,ROUTE=448,SPACE=20<<20;
#define C22(z) do{int rc_=int(z);if(rc_){fprintf(stderr,"error %d at %d\n",rc_,__LINE__);std::exit(3);}}while(0)
inline void poll_stop(){if(!access("halt",F_OK)||!access("../stop",F_OK)||!access("../../pause",F_OK))std::exit(4);}
inline void pin(int cpu){cpu_set_t mask;CPU_ZERO(&mask);CPU_SET(cpu,&mask);if(sched_setaffinity(0,sizeof(mask),&mask))std::exit(6);}
inline float value(H x){float y;unsigned u=unsigned(x)<<16;memcpy(&y,&u,4);return y;}
inline H round16(float x){unsigned y;memcpy(&y,&x,4);return H((y+32767u+((y>>16)&1u))>>16);}
__device__ __forceinline__ unsigned hash(unsigned x){
 x=(x^(x>>16))*0x21f0aaadu;x=(x^(x>>15))*0x735a2d97u;return x^(x>>15);
}
__global__ void fill(H*x,H*s,unsigned char*w,unsigned char*sc,int e,int rows,unsigned seed){
 int i=blockIdx.x*blockDim.x+threadIdx.x,stride=gridDim.x*blockDim.x;
 for(int j=i;j<e*WIDTH_W;j+=stride)w[j]=j%WIDTH_W>=18*WIDTH_W/20?0:(unsigned char)hash(j+seed);
 for(int j=i;j<e*WIDTH_S;j+=stride)sc[j]=121+hash(j*9337+seed)%6;
 for(int j=i;j<ST*rows*6*K;j+=stride){
    unsigned v=hash(j*47981+seed);
    x[j]=(j%K<288&&(v&7))?H((v&0x8070)|((110+((v>>16)%16))<<7)):0;
 }
 for(int j=i;j<ST*rows*D;j+=stride){
    unsigned v=hash(j*88193+seed);
    s[j]=(v%13)?H((v&0x807f)|((110+((v>>8)%19))<<7)):0;
 }
}
__global__ void verify(const H*raw,const H*base,const H*y,const H*expected,int words,unsigned*bad){
 unsigned errors=0;
 for(int j=threadIdx.x+blockIdx.x*blockDim.x;j<words*6;j+=blockDim.x*gridDim.x){
    errors+=raw[j]!=base[j];if(j<words)errors+=y[j]!=expected[j];
 }
 if(errors)atomicAdd(bad,errors);
}
__global__ void time_at(U*t){*t=sweep22::ns();}
__global__ void skew22(int n){sweep22::delay(n);}
__device__ __forceinline__ int pos(int k,int m){int tile=k/(32*m);return ((k/32)-tile*m)*1280+tile*32+(k&31);}
__global__ void finish(const U*__restrict__ local,U*__restrict__ out,Region*h,U*seq,int rank,int m,int bands,int ratio,int gap,
                       WarmList table,int active){
 int i=blockIdx.x,t=threadIdx.x,T=blockDim.x;
 if(i>=bands){if(active)warm16(table,7,i-bands,gridDim.x-bands,true);return;}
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
                       WarmList table,int active,int order,int batch,int after){
 int i=blockIdx.x,t=threadIdx.x,T=blockDim.x;
 if(i>=bands){if(active)warm16(table,7,i-bands,gridDim.x-bands,true);return;}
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

__global__ void packsc54(const unsigned char*src,unsigned char*dst,int size){
 for(int k=threadIdx.x+blockIdx.x*blockDim.x;k<size/2;k+=gridDim.x*blockDim.x){
    int i=8*(k/4)+(k%4);
    int a=int(src[i])-112,b=int(src[i+4])-112;
    dst[k]=unsigned(a|(b<<4));
 }
}
using exact54=int(*)(const U*,U*,Region*,U*,int,int,const WarmList*,const int*,int,int,cudaStream_t);
struct Card{
  cudaStream_t s;
  cudaGraph_t graph;cudaGraphExec_t launch;
  H *x,*shared,*base,*raw,*local,*output,*expected;
  int *ids,*locks,*flag;
  unsigned char *w,*sc,*bank,*sc54;float*temp;
  unsigned *bad,*events,*seq;
  U *generation,*epoch,*clk;
  Region*mapped;
};
struct Api{
 exact54 before,after;
 using original=int(*)(const void*,const void*,const void*,void*,void*,int*,const int*,const int*,const int*,const float*,int,int,int,int,int,cudaStream_t);
 using notify=int(*)(const void*,const void*,const void*,void*,void*,int*,const int*,const int*,const int*,const float*,int,int,int,int,int,cudaStream_t,const end22::Params*);
 using oldreduce=int(*)(const Vec*,const Vec*,Vec*,Region*,unsigned*,int,int,cudaStream_t,Plan,int,const WarmList*,int,int,const int*);
 original orig,group;notify emit;oldreduce legacy;
 static void*symbol(const char*file,const char*name){
     void*h=dlopen(file,RTLD_NOW|RTLD_LOCAL);if(!h){fprintf(stderr,"load %s %s\n",file,dlerror());std::exit(5);}
     void* op=dlsym(h,name);if(!op)std::exit(9);return op;
 }
 Api(){
    after=(exact54)symbol("./librelay57.so","column57");
    before=(exact54)symbol("./libendbus22.so","endbus22");
    orig=(original)symbol("../../../vr18vk4/vllm/model_executor/layers/fused_moe/experts/libshort.so","gemm");
    group=(original)symbol("../experts22/libdown22.so","down22");
    emit=(notify)symbol("../experts22/libscaleend24.so","enddown22");
    legacy=(oldreduce)symbol("../../../vr18vk4/vllm_sm80/distributed/libselect.so","anticipate16b");
 }
};
Plan plan(int m){
 if(m==4)return {8,0,3,4700,256,44,1};
 if(m==5)return {8,0,4,4700,256,44,2};
 if(m==6)return {8,0,6,3200,256,44,2};
 if(m==8)return {8,0,8,3900,256,44,2};
 return {8,0,8,3200,256,44,2};
}
WarmList warm(Card&c,int m,bool full){
    WarmList z{};int len=0;
    auto add=[&](int n){if(!full)n=256;z.span[z.count++]={c.bank+len,n,0};len+=n;};
    add(5120*1792);add(1280*4096);
    if(m<=5){add(5120*1792/32);add(1280*4096/32);}
    if(m==5){add(1024*4096);z.unused=1;}
    assert(admissible(z)&&len<=SPACE);
    return z;
}
struct Option{int slot,mode,bands,ratio,gap,n,order,after;};
std::vector<Option> options(int phase,int m){
    int b=m==4?8:6,r=2,g=m==4?0:333;
    std::vector<Option>v{{0,4,b,r,g,1,0,630},{1,4,b,r,g,2,1,320}};
    return v;
}
void schedule(int*m,int k,int span,int seed){
    std::mt19937 gen(seed);
    for(int b=0;b<ST;b++){
       int* z=m+b*ROUTE;
       int n=std::min(span,k*6);int target=std::min(n,12+k+(b*3)%5);
       if(b==1)target=6;
       if(b==2)target=n;
       std::fill(z,z+384,k*6);std::fill(z+384,z+ROUTE,0);
       std::vector<int> keys(span);std::iota(keys.begin(),keys.end(),0);
       std::shuffle(keys.begin(),keys.end(),gen);keys.resize(target);std::sort(keys.begin(),keys.end());
       std::vector<int> index(target),slots(target);std::iota(index.begin(),index.end(),0);
       std::shuffle(index.begin(),index.end(),gen);
       for(int j=0;j<6*k;j++){
          int col=index[j%target];assert(slots[col]<8);z[col*8+slots[col]++]=j;
       }
       for(int j=0;j<target;j++)z[384+j]=keys[j];
       z[432]=target*8;
    }
}
void down(Api&api,Card&c,H*dst,int b,int m,int r,int arm){
    auto*ids=c.ids+b*ROUTE;
    auto*x=c.x+K*b*6*m;
    auto*s=c.shared+D*b*m;
    #define CALL22 x,c.w,c.sc,dst,c.temp,c.locks,ids,ids+384,ids+432,nullptr,m*6,D,K,1,1,c.s
    if(arm<2)C22(api.orig(CALL22));
    else if(arm<4)C22(api.group(CALL22));
    else{
       end22::Params p{(U*)s,(U*)c.local,c.events,c.generation,(U*)c.mapped[1].inputs[r],(U*)c.mapped[2].inputs[r],c.bad,2,0};
       C22(api.emit(x,c.w,c.sc54,dst,c.temp,c.locks,ids,ids+384,ids+432,nullptr,m*6,D,K,1,1,c.s,&p));
    }
    #undef CALL22
}
void run(int phase,int reps,int seed){
 int n=0;C22(cudaGetDeviceCount(&n));assert(n==8&&!std::getenv("P102_ISOLATED_PEER_CHECK"));
 int maxm=phase?8:4,nexpert=phase?80:20;
 bool ahead=phase==2;
 Api api;Card gpu[8]{};
 size_t extent=3*sizeof(Region);
 auto*area=(Region*)mmap(nullptr,extent,PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_SHARED,-1,0);
 assert(area!=MAP_FAILED);madvise(area,extent,MADV_NOHUGEPAGE);
 for(int r=0;r<8;r++){
    pin(r<2?18:112);
    for(int i=0;i<3;i++)memset(area[i].inputs[r],0,WIDTH);
 }
 for(int i=0;i<3;i++){memset(area+i,0,offsetof(Region,inputs));memset(area[i].output,0,WIDTH);}
 pin(18);
 C22(cudaHostRegister(area,extent,cudaHostRegisterMapped|cudaHostRegisterPortable));
 for(int r=0;r<8;r++){
    poll_stop();C22(cudaSetDevice(r));auto&c=gpu[r];
    size_t free,total;C22(cudaMemGetInfo(&free,&total));
    if(free<(phase?(345ull<<20):(146ull<<20)))std::exit(8);
    C22(cudaStreamCreateWithFlags(&c.s,cudaStreamNonBlocking));
    C22(cudaHostGetDevicePointer((void**)&c.mapped,area,0));
    #define ALLOC22(p,n) C22(cudaMalloc(&c.p,(n)*sizeof(*c.p)))
    int words=maxm*D*ST;
    ALLOC22(x,maxm*6*K*ST);ALLOC22(shared,words);ALLOC22(base,words*6);ALLOC22(raw,words*6);
    ALLOC22(local,maxm*D);ALLOC22(output,words);ALLOC22(expected,words);
    ALLOC22(ids,ST*ROUTE);ALLOC22(locks,512);ALLOC22(flag,32);ALLOC22(bad,1);
    ALLOC22(w,nexpert*WIDTH_W);ALLOC22(sc,nexpert*WIDTH_S);ALLOC22(sc54,nexpert*WIDTH_S/2);ALLOC22(temp,SCRATCH);
    ALLOC22(events,64);ALLOC22(seq,128);ALLOC22(generation,64);ALLOC22(epoch,64);ALLOC22(clk,2);
    #undef ALLOC22
    if(ahead){C22(cudaMalloc(&c.bank,SPACE));C22(cudaMemset(c.bank,23+r,SPACE));}
    else c.bank=c.w;
    int flag[32]={1,7};
    C22(cudaMemcpy(c.flag,flag,sizeof(flag),cudaMemcpyHostToDevice));
    C22(cudaMemset(c.locks,0,2048));C22(cudaMemset(c.temp,0,SCRATCH*4));
    fill<<<1024,256,0,c.s>>>(c.x,c.shared,c.w,c.sc,nexpert,maxm,seed+r*3284351u);
    packsc54<<<96,256,0,c.s>>>(c.sc,c.sc54,nexpert*WIDTH_S);
    C22(cudaDeviceSynchronize());
    size_t post;C22(cudaMemGetInfo(&post,&total));
    fprintf(stderr,"context %d %zu %zu\n",r,free>>20,post>>20);
    if(post<(phase?(245ull<<20):(106ull<<20)))std::exit(8);
 }
 std::mt19937 rng(seed);std::vector<int> widths{4};
 if(phase!=2)std::exit(58);widths={4,6};
 std::shuffle(widths.begin(),widths.end(),rng);
 puts("world,rows,skew,rep,mode,path,tiles,weight,pace,warm,experts,max_us,mean_us,min_us,checks");
 for(int m:widths){
    poll_stop();
    std::vector<int> id(ST*ROUTE);schedule(id.data(),m,nexpert,seed+m);
    const int words=m*D*ST;
    std::vector<H> tmp(words*6),ref(words),side(words);std::vector<float> sum(words,0.f);
    for(int r=0;r<8;r++){
        auto&c=gpu[r];C22(cudaSetDevice(r));
        C22(cudaMemcpy(c.ids,id.data(),id.size()*4,cudaMemcpyHostToDevice));
        for(int i=0;i<ST;i++)down(api,c,c.base+6*m*D*i,i,m,r,0);
        C22(cudaStreamSynchronize(c.s));
        C22(cudaMemcpy(tmp.data(),c.base,words*12,cudaMemcpyDeviceToHost));
        C22(cudaMemcpy(side.data(),c.shared,words*2,cudaMemcpyDeviceToHost));
        int nonzero=0;
        for(int i=0;i<words;i++){
            float a=0;
            for(int k=0;k<6;k++)a+=value(tmp[(i/D*6+k)*D+i%D]);
            assert(std::isfinite(a));nonzero+=a!=0;
            sum[i]+=value(round16(value(round16(a))+value(side[i])));
        }
        assert(nonzero>words/2);
    }
    for(int i=0;i<words;i++)ref[i]=round16(sum[i]);
    for(int r=0;r<8;r++){C22(cudaSetDevice(r));C22(cudaMemcpy(gpu[r].expected,ref.data(),words*2,cudaMemcpyHostToDevice));}
    auto choices=options(phase,m);
    for(int skew:{0,1550,3500,6900}){
      std::shuffle(choices.begin(),choices.end(),rng);
      for(auto opt:choices){
        const char* filter=std::getenv("P102_LAYOUTS43");
        if(filter&&opt.slot){
            std::string x=std::string(",")+filter+",";
            if(x.find(std::string(",")+std::to_string(opt.slot)+",")==std::string::npos)continue;
        }
        poll_stop();memset(area,0,extent);
        for(int r=0;r<8;r++){
            C22(cudaSetDevice(r));auto&c=gpu[r];
            C22(cudaMemset(c.events,0,64*4));C22(cudaMemset(c.seq,0,128*4));C22(cudaMemset(c.generation,0,64*8));
            C22(cudaMemset(c.epoch,0,64*8));C22(cudaDeviceSynchronize());
            auto table=warm(c,m,ahead);
            int blocks=ahead?(m<=5?96:64):0;
            auto p=plan(m);
            C22(cudaStreamBeginCapture(c.s,cudaStreamCaptureModeThreadLocal));
            for(int i=0;i<ST;i++){
                if(i==WARM)time_at<<<1,1,0,c.s>>>(c.clk);
                if(skew)skew22<<<1,1,0,c.s>>>((i*5+3)%8==r?skew:0);
                auto y=c.output+i*m*D;auto x=c.raw+i*6*m*D;auto s=c.shared+i*m*D;
                down(api,c,x,i,m,r,opt.mode);
                if(opt.mode==0||opt.mode==2){
                    C22(api.legacy((Vec*)x,(Vec*)s,(Vec*)y,c.mapped,c.seq,r,m*10240,c.s,p,6,&table,7,blocks,c.flag+1));
                }else if(opt.mode==1||opt.mode==3){
                    combo22::Control ctl{};
                    ctl.host=c.mapped+1;ctl.enabled=c.flag;ctl.epoch=(unsigned*)c.epoch;
                    C22(measured22((Vec*)x,(Vec*)s,(Vec*)y,c.mapped,c.seq,r,m*10240,c.s,p,6,&table,7,blocks,c.flag+1,nullptr,&ctl));
                }else{
                    auto call57=opt.slot?api.after:api.before;
                    C22(call57((U*)c.local,(U*)y,c.mapped+1,c.epoch,r,m,&table,c.flag+1,7,blocks,c.s));
                }
                if(i==WARM+N-1)time_at<<<1,1,0,c.s>>>(c.clk+1);
            }
            C22(cudaGetLastError());C22(cudaStreamEndCapture(c.s,&c.graph));
            C22(cudaGraphInstantiate(&c.launch,c.graph,0));
            C22(cudaGraphUpload(c.launch,c.s));C22(cudaStreamSynchronize(c.s));
        }
        for(int rep=-2;rep<reps;rep++){
            poll_stop();
            for(int r=0;r<8;r++){
                C22(cudaSetDevice(r));auto&c=gpu[r];
                C22(cudaMemsetAsync(c.bad,0,4,c.s));C22(cudaMemsetAsync(c.raw,0xff,12*words,c.s));C22(cudaMemsetAsync(c.output,0xff,2*words,c.s));
            }
            for(int r=0;r<8;r++){C22(cudaSetDevice(r));C22(cudaGraphLaunch(gpu[r].launch,gpu[r].s));}
            for(int r=0;r<8;r++){
                C22(cudaSetDevice(r));auto&c=gpu[r];
                verify<<<768,256,0,c.s>>>(c.raw,c.base,c.output,c.expected,words,c.bad);
            }
            double lo=1e8,hi=0,mean=0;
            for(int r=0;r<8;r++){
                C22(cudaSetDevice(r));auto&c=gpu[r];
                C22(cudaStreamSynchronize(c.s));U pair[2];unsigned bad;
                C22(cudaMemcpy(&bad,c.bad,4,cudaMemcpyDeviceToHost));C22(cudaMemcpy(pair,c.clk,16,cudaMemcpyDeviceToHost));
                if(bad||area[0].fault[r].v||area[1].fault[r].v||pair[1]<=pair[0]){
                    fprintf(stderr,"mismatch rank=%d rep=%d m=%d arm=%d errors=%u\n",r,rep,m,opt.slot,bad);std::exit(16);
                }
                double took=.001*(pair[1]-pair[0])/N;
                lo=std::min(lo,took);hi=std::max(hi,took);mean+=took/8;
            }
            if(rep>=0)printf("8,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%d\n",m,skew,rep,opt.slot,opt.mode,opt.bands,opt.ratio,opt.gap,int(ahead),nexpert,hi,mean,lo,words*7*8);
        }
        for(int r=0;r<8;r++){
            auto&c=gpu[r];C22(cudaSetDevice(r));C22(cudaGraphExecDestroy(c.launch));C22(cudaGraphDestroy(c.graph));
        }
        fflush(stdout);
      }
    }
 }
 for(int r=0;r<8;r++){
    auto&c=gpu[r];C22(cudaSetDevice(r));C22(cudaStreamDestroy(c.s));
    if(ahead)C22(cudaFree(c.bank));
    std::vector<void*> pointers={c.x,c.shared,c.base,c.raw,c.local,c.output,c.expected,c.ids,c.locks,c.flag,
        c.w,c.sc,c.sc54,c.temp,c.bad,c.events,c.seq,c.generation,c.epoch,c.clk};
    for(auto p:pointers)C22(cudaFree(p));
 }
 C22(cudaHostUnregister(area));munmap(area,extent);
}


}
int main(int argc,char**argv){
 if(argc!=6||!std::getenv("AUTHORIZED_IDLE_BENCHMARK")||atoi(argv[1])!=8)return 1;
 int phase=atoi(argv[2]),reps=atoi(argv[3]),seed=atoi(argv[4]);
 if(phase<0||phase>2||reps<1||reps>24||seed<=0)return 2;
 ffn22::run(phase,reps,seed);return 0;
}

