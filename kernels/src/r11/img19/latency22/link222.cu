// Public hardware loopback. Private memory, ordinary production all-gather ABI.
#include <cuda_runtime.h>
#include "../../../engine/link.h"
#include <unistd.h>
#include <sys/mman.h>
#include <sched.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <dlfcn.h>
#include <algorithm>
#include <random>
#include <vector>
using U=unsigned;
using T=unsigned long long;
static_assert(HDR==16384&&NRANK==8);
using gather=int(*)(void*,void*,void*,void*,void*,int,int,int,int,cudaStream_t);
constexpr int R=8,L=65536,N=24,W=4,TOTAL=N+W+2; // sizes in 32-bit words
constexpr int LENGTH=336*8, BUFFER=HDR+16*L;
#define CK(z) do{int c_=int(z);if(c_){fprintf(stderr,"CUDA transport %d at %d\n",c_,__LINE__);std::exit(5);}}while(0)
__device__ __forceinline__ T globalTime(){
 T t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;
}
__global__ void stamp(T* x){*x=globalTime();}
__global__ void idle_for(int delay){T a=globalTime();while(globalTime()-a<T(delay)){}}
__device__ __forceinline__ U value(U seed,int rank,int step,int loc){
 U v=seed+U(rank)*991753363u+U(step)*1635707227u+U(loc)*1488357311u;
 v=(v^(v>>16))*0x9e3779b9u;return v^(v>>13);
}
__global__ void fill(U*src,int m,int rank,U seed){
 int n=336*m;
 for(int i=threadIdx.x+blockIdx.x*blockDim.x;i<TOTAL*n;i+=blockDim.x*gridDim.x)
    src[i]=value(seed,rank,i/n,i%n);
}
__global__ void check(const U*dst,int m,U seed,U*bad){
 int n=336*m,err=0;
 for(int i=threadIdx.x+blockIdx.x*blockDim.x;i<TOTAL*n*R;i+=blockDim.x*gridDim.x){
    int step=i/(n*R),at=i%(n*R);
    int src=0,loc=0;
    if(at<12*m*R){src=at/(12*m);loc=at%(12*m);}
    else if(at<332*m*R){
       at-=12*m*R;src=(at/320)%R;loc=12*m+(at/(320*R))*320+at%320;
    }else {at-=332*m*R;src=at/(4*m);loc=332*m+at%(4*m);}
    err+=dst[i]!=value(seed,src,step,loc);
 }
 if(err)atomicAdd(bad,U(err));
}
__global__ void pack(const uint4*src,uint4*dst,int m){
 int z=threadIdx.x+blockDim.x*blockIdx.x;
 if(z<m*83){
    int row=z/83,c=z%83;
    dst[z]=src[c<3?row*3+c:3*m+row*80+c-3];
 }
}
template<int Op>
__global__ void split(const uint4*src,uint4*dst,int m){
 int z=threadIdx.x+blockDim.x*blockIdx.x;
 if constexpr(Op==0||Op==1){
   if(z<m*R*3){int row=z/3;dst[z]=src[row*83+z%3];}
 }
 if constexpr(Op!=1){
   if(z<m*R*80){
      int row=z/(80*R),r=(z/80)%R,col=z%80;
      dst[3*m*R+z]=src[(r*m+row)*(Op==3?80:83)+(Op==3?0:3)+col];
   }
 }
}
void pin(int n){cpu_set_t s;CPU_ZERO(&s);CPU_SET(n,&s);assert(!sched_setaffinity(0,sizeof(s),&s));}
void guard(){if(!access("halt",F_OK)||!access("../stop",F_OK)||!access("../../pause",F_OK))std::exit(7);}
struct Card{cudaStream_t stream;U *source,*tmp,*received,*dest,*seq,*bad;T*times;void*area;cudaGraph_t g[3];cudaGraphExec_t ex[3];};

static int socket222(int rank){
 const char* p=std::getenv("P102_NODE222");
 if(!p||std::strlen(p)!=8||rank<0||rank>=8)std::exit(21);
 if(p[rank]!='0'&&p[rank]!='1')std::exit(22);
 return (p[rank]=='0')?18:112;
}
static void identify222(int r){
 char pci[32]={};
 if(cudaDeviceGetPCIBusId(pci,sizeof(pci),r)!=cudaSuccess)std::exit(11);
 fprintf(stderr,"pcislot %d %s\n",r,pci);
}

int main(int argc,char**argv){
 if(argc!=6||!getenv("AUTHORIZED_IDLE_BENCHMARK")||strcmp(getenv("AUTHORIZED_IDLE_BENCHMARK"),"1")||atoi(argv[1])!=8||getenv("P102_ISOLATED_PEER_CHECK"))return 1;
 int count=0;CK(cudaGetDeviceCount(&count));assert(count==R);
 int rep=atoi(argv[3]),seed=atoi(argv[4]);assert(rep>0&&rep<=32&&seed>0);
 auto module=dlopen("../../../vr18k5_merge202/vllm_sm80/distributed/libp102link.so",RTLD_NOW|RTLD_LOCAL);
 assert(module);auto op=(gather)dlsym(module,"small_gather");assert(op);
 auto*host=(unsigned char*)mmap(nullptr,BUFFER,PROT_READ|PROT_WRITE,MAP_SHARED|MAP_ANONYMOUS,-1,0);
 assert(host!=MAP_FAILED);madvise(host,BUFFER,MADV_NOHUGEPAGE);
 pin(18);memset(host,0,HDR);
 for(int r=0;r<R;r++){pin(socket222(r));for(int j:{r,r+8})memset(host+HDR+j*L,0,L);}
 pin(18);CK(cudaHostRegister(host,BUFFER,cudaHostRegisterPortable|cudaHostRegisterMapped));
 Card a[R]{};
 for(int r=0;r<R;r++){
    guard();CK(cudaSetDevice(r));auto&c=a[r];
    identify222(r);size_t f,n,g;CK(cudaMemGetInfo(&f,&n));assert(f>(350ull<<20));
    CK(cudaStreamCreateWithFlags(&c.stream,cudaStreamNonBlocking));CK(cudaHostGetDevicePointer(&c.area,host,0));
    CK(cudaMalloc(&c.source,TOTAL*LENGTH*4));CK(cudaMalloc(&c.tmp,LENGTH*4));
    CK(cudaMalloc(&c.received,LENGTH*4*R));CK(cudaMalloc(&c.dest,TOTAL*LENGTH*4*R));
    CK(cudaMalloc(&c.seq,64));CK(cudaMalloc(&c.bad,4));CK(cudaMalloc(&c.times,16));
    CK(cudaMemset(c.seq,0,64));CK(cudaDeviceSynchronize());CK(cudaMemGetInfo(&g,&n));
    assert(g>(256ull<<20));fprintf(stderr,"context %d %zu %zu\n",r,f>>20,g>>20);
 }
 std::mt19937 gen(seed);
 puts("world,rows,skew,rep,mode,path,tiles,weight,pace,warm,experts,max_us,mean_us,min_us,checks");
 std::vector<int> sizes={4,5,6,7,8};std::shuffle(sizes.begin(),sizes.end(),gen);
 for(int m:sizes)for(int skew:{0,1550,3500,6900}){
   guard();
   for(int r=0;r<R;r++){
     CK(cudaSetDevice(r));auto&c=a[r];auto st=c.stream;
     for(int opi:{0,1,2}){
       CK(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
       for(int b=0;b<TOTAL;b++){
          if(b==W)stamp<<<1,1,0,st>>>(c.times);
          if(skew&&((b*5+1)%8==r))idle_for<<<1,1,0,st>>>(skew);
          U*x=c.source+b*m*336,*y=c.dest+b*m*336*R;
          auto exchange=[&](U*in,U*out,int words){CK(op(in,out,c.area,host,c.seq,r,words*4,L,24,st));};
          if(opi==0){
             exchange(x,y,12*m);exchange(x+332*m,y+332*m*R,4*m);
             exchange(x+12*m,c.received,320*m);
             split<3><<<(80*R*m+127)/128,128,0,st>>>((uint4*)c.received,(uint4*)y,m);
          }else{
             pack<<<(m*83+127)/128,128,0,st>>>((uint4*)x,(uint4*)c.tmp,m);
             exchange(c.tmp,c.received,332*m);
             if(opi==1){
                split<1><<<2,128,0,st>>>((uint4*)c.received,(uint4*)y,m);
                split<2><<<(80*R*m+127)/128,128,0,st>>>((uint4*)c.received,(uint4*)y,m);
             }else split<0><<<(80*R*m+127)/128,128,0,st>>>((uint4*)c.received,(uint4*)y,m);
             exchange(x+332*m,y+332*m*R,4*m);
          }
          if(b==W+N-1)stamp<<<1,1,0,st>>>(c.times+1);
       }
       CK(cudaGetLastError());CK(cudaStreamEndCapture(st,&c.g[opi]));
       CK(cudaGraphInstantiate(&c.ex[opi],c.g[opi],0));CK(cudaGraphUpload(c.ex[opi],st));CK(cudaStreamSynchronize(st));
     }
   }
   for(int j=-3;j<rep;j++){
     std::vector<int> options={0,1,2};std::shuffle(options.begin(),options.end(),gen);U code=gen();
     for(int k:options){
       guard();
       for(int r=0;r<R;r++){
           auto&c=a[r];CK(cudaSetDevice(r));CK(cudaMemsetAsync(c.bad,0,4,c.stream));
           fill<<<96,256,0,c.stream>>>(c.source,m,r,code);
       }
       for(int r=0;r<R;r++){CK(cudaSetDevice(r));CK(cudaGraphLaunch(a[r].ex[k],a[r].stream));}
       for(int r=0;r<R;r++){
          CK(cudaSetDevice(r));auto&c=a[r];check<<<256,256,0,c.stream>>>(c.dest,m,code,c.bad);
       }
       double lo=1e10,hi=0,sum=0;
       for(int r=0;r<R;r++){
          CK(cudaSetDevice(r));auto&c=a[r];CK(cudaStreamSynchronize(c.stream));T range[2];U changed=0;
          CK(cudaMemcpy(range,c.times,16,cudaMemcpyDeviceToHost));CK(cudaMemcpy(&changed,c.bad,4,cudaMemcpyDeviceToHost));
          if(changed||range[1]<=range[0]||((Flags*)host)->error.value){
             fprintf(stderr,"mismatch rank=%d arm=%d m=%d corrupt=%u\n",r,k,m,changed);return 8;
          }
          double us=.001*(range[1]-range[0])/N;
          lo=std::min(lo,us);hi=std::max(hi,us);sum+=us;
       }
       if(j>=0)printf("8,%d,%d,%d,%d,0,8,0,0,1,0,%.6f,%.6f,%.6f,%d\n",m,skew,j,k,hi,sum/R,lo,TOTAL*R*R*m*336);
     }
     fflush(stdout);
   }
   for(int r=0;r<R;r++){
     CK(cudaSetDevice(r));for(int k:{0,1,2}){CK(cudaGraphExecDestroy(a[r].ex[k]));CK(cudaGraphDestroy(a[r].g[k]));}
   }
 }
 for(int r=0;r<R;r++){
   CK(cudaSetDevice(r));auto&c=a[r];CK(cudaStreamDestroy(c.stream));
   for(auto x:{c.source,c.tmp,c.received,c.dest,c.seq,c.bad})CK(cudaFree(x));CK(cudaFree(c.times));
 }
 CK(cudaHostUnregister(host));munmap(host,BUFFER);return 0;
}
