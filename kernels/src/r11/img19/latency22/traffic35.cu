// Aggregate bandwidth across the same eight VMM windows. This is a
// finite transfer diagnostic, never imported by the engine itself.
#define main keep_owner35
#include "owner22.cu"
#undef main
#include <array>
using U=unsigned long long;
constexpr int STR=512*1024/4, PAD=128, LOOPS=24;
struct Table{uint4*p[8];};
__global__ void wait35(const volatile unsigned*p){
 auto start=clock64();if(!threadIdx.x)while(!*p){if(clock64()-start>3000000000ull)asm volatile("trap;");__nanosleep(40);}
}
template<int M>
__global__ void issue35(const uint4* in,Table dst,int n,int lanes){
 int lane=blockIdx.y;
 for(int k=threadIdx.x+blockIdx.x*blockDim.x;k<n;k+=gridDim.x*blockDim.x){
   uint4 x=in[k];
   if constexpr(M==1){
      U v=U(x.x)|(U(x.y)<<32),w=U(x.z)|(U(x.w)<<32);
      auto p=(U*)(dst.p[lane]+k);
      asm volatile("st.relaxed.sys.global.u64 [%0],%1;\n\tst.relaxed.sys.global.u64 [%2],%3;"::"l"(p),"l"(v),"l"(p+1),"l"(w):"memory");
   }else if constexpr(M==3){
      for(int j=0;j<lanes;j++)dst.p[j][k]=x;
   }else dst.p[lane][k]=x;
 }
 if constexpr(M==2)__threadfence_system();
}
__global__ void guard35(const V*x,int n,int to,unsigned mask,V*bad){
 int source=blockIdx.y;
 V val=0;
 for(V i=threadIdx.x+blockIdx.x*blockDim.x;i<n+2*PAD;i+=blockDim.x*gridDim.x){
    V expect=(i>=PAD&&i<PAD+n&&(mask&(1u<<source)))?data22(401622u+source,i-PAD):0;
    if(x[STR*source+i]!=expect)val++;
 }
 if(val)atomicAdd(bad,val);
}
int route(int s,int d,int config){
 if(s==d)return 0;
 switch(config){
   case 0:return s==0&&d==1;
   case 1:return s==0&&d==2;
   case 2:return s==0&&d==6;
   case 3:return s<2&&d==(1-s);
   case 4:return (s==0&&d==2)||(s==2&&d==0);
   case 5:return d==(s^1);
   case 6:return d==(s+1)%8;
   case 7:return d==(s+4)%8;
   case 8:return s==1;
   case 9:return d==1;
   case 10:return s<4&&d>=4;
   case 11:return s>=4&&d<4;
   case 12:return s>=2&&d>=2;
   case 13:return (s<2)!=(d<2);
   case 14:return 1;
   case 15:return !(s&1)&&d==s+1;
   case 16:return s>=2&&d==(s^1);
   case 17:return s>=2&&s<5&&d>=5;
   default:return 0;
 }
}
struct Lane {
 cudaStream_t stream;
 cudaEvent_t a,b;
 cudaGraph_t g;cudaGraphExec_t exec;
 unsigned* ctl;unsigned *bad,*data;
 int n;
};
bool verified(int id,Lane&l,arena22::Mapping*map,int count,int method){
 rt(cudaSetDevice(id),"owner");
 rt(cudaMemset(l.bad,0,4),"count");
 unsigned mask=0;for(int i=0;i<8;i++)mask|=route(i,id,method)<<i;
 guard35<<<dim3(48,8),256>>>(map[id].p<V>(),count/4,id,mask,l.bad);sync();
 unsigned v=0;rt(cudaMemcpy(&v,l.bad,4,cudaMemcpyDeviceToHost),"readback");
 return v==0;
}
void traffic(){
 if(arena22::init(true)!=8)throw std::runtime_error("ranks");
 arena22::Mapping g[8];Lane h[8]{};
 unsigned *go=nullptr;rt(cudaHostAlloc(&go,4096,cudaHostAllocMapped|cudaHostAllocPortable),"start flag");
 for(int i=0;i<8;i++){
   g[i].setup(i,8,4u<<20,true);auto& l=h[i];
   rt(cudaSetDevice(i),"device");rt(cudaHostGetDevicePointer((void**)&l.ctl,go,0),"signal");
   rt(cudaStreamCreateWithFlags(&l.stream,cudaStreamNonBlocking),"stream");rt(cudaEventCreate(&l.a),"first");rt(cudaEventCreate(&l.b),"last");
   rt(cudaMalloc(&l.data,STR*4),"local");rt(cudaMalloc(&l.bad,4),"guard");
   init22<<<96,256>>>(l.data,STR,401622u+i);sync();
 }
 puts("case,copy,bytes,step,max_us,min_us,rank,out,GBps");
 for(int n:{4096,40960,262144})for(int id=0;id<18;id++)for(int mode=0;mode<4;mode++){
   if(mode==3&&id<8)continue;
   for(int i=0;i<8;i++){
     Lane &l=h[i];rt(cudaSetDevice(i),"choose");
     rt(cudaMemset(g[i].p<V>(),0,g[i].bytes),"zero");sync();
     Table t{};l.n=0;
     for(int k=1;k<=8;k++){
       int r=(i+k)%8;
       if(route(i,r,id))t.p[l.n++]=(uint4*)(g[r].p<V>()+i*STR+PAD);
     }
     if(!l.n)continue;
     rt(cudaStreamBeginCapture(l.stream,cudaStreamCaptureModeThreadLocal),"capture");
     for(int j=0;j<LOOPS;j++){
        auto launch=dim3(std::max(1,std::min(64,(n+4095)/4096)),mode==3?1:l.n);
        #define WRITE(M) if(mode==M)issue35<M><<<launch,256,0,l.stream>>>((const uint4*)l.data,t,n/16,l.n)
        WRITE(0);WRITE(1);WRITE(2);WRITE(3);
        #undef WRITE
     }
     rt(cudaStreamEndCapture(l.stream,&l.g),"end");
     rt(cudaGraphInstantiate(&l.exec,l.g,0),"instantiate");rt(cudaGraphUpload(l.exec,l.stream),"upload");sync();
   }
   for(int k=-1;k<4;k++){
     __atomic_store_n(go,0,__ATOMIC_SEQ_CST);
     for(int i=0;i<8;i++)if(h[i].n){
       auto&l=h[i];rt(cudaSetDevice(i),"select");
       wait35<<<1,32,0,l.stream>>>(l.ctl);rt(cudaEventRecord(l.a,l.stream),"begin");
       rt(cudaGraphLaunch(l.exec,l.stream),"copy");rt(cudaEventRecord(l.b,l.stream),"finish");
     }
     __atomic_store_n(go,1,__ATOMIC_SEQ_CST);
     double p=0,q=1e9;int r=-1,total=0;
     for(int i=0;i<8;i++)if(h[i].n){
       auto&l=h[i];rt(cudaSetDevice(i),"gather");rt(cudaStreamSynchronize(l.stream),"drain");
       float ms;rt(cudaEventElapsedTime(&ms,l.a,l.b),"duration");
       double us=ms*1000./LOOPS;if(us>p)p=us,r=i;q=std::min(q,us);total+=l.n;
     }
     if(k>=0)printf("%d,%d,%d,%d,%.4f,%.4f,%d,%d,%.4f\n",id,mode,n,k,p,q,r,total,total*n/(p*1000.));
   }
   for(int i=0;i<8;i++){
     if(!verified(i,h[i],g,n,id))throw std::runtime_error("payload/guard error");
     if(h[i].n){rt(cudaGraphExecDestroy(h[i].exec),"destroy");rt(cudaGraphDestroy(h[i].g),"delete");}
   }
   fflush(stdout);
 }
 for(int i=7;i>=0;i--){auto&l=h[i];rt(cudaSetDevice(i),"finish");
   rt(cudaFree(l.data),"free");rt(cudaFree(l.bad),"free");rt(cudaEventDestroy(l.a),"free");rt(cudaEventDestroy(l.b),"free");rt(cudaStreamDestroy(l.stream),"free");g[i].release();}
 rt(cudaFreeHost(go),"release");
}
int main(int argc,char**v){
 if(argc!=2||strcmp(v[1],"exact"))return 1;
 try{traffic();return 0;}catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());return 3;}
}
