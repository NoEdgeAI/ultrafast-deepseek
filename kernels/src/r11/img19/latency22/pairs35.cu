// Per-direction occupied PCIe performance with explicit 4 MiB device
// mappings. No global peer enablement. Check the final data on the owner.
#define main check_owner_legacy
#include "owner22.cu"
#undef main
#include <chrono>
#include <cmath>
using A=unsigned long long;
template<int mode> __global__ void writer(const uint4 *in,uint4 *p,int n){
 int i=threadIdx.x+blockIdx.x*blockDim.x;
 int stride=blockDim.x*gridDim.x;
 if constexpr(mode==0){
    for(int x=i;x<n;x+=stride)p[x]=in[x];
 }else if constexpr(mode==1){
    for(int x=i;x<n*2;x+=stride){
        A v=((const A*)in)[x]; A*q=(A*)p+x;
        asm volatile("st.relaxed.sys.global.u64 [%0],%1;" :: "l"(q),"l"(v):"memory");
    }
 }else{
    for(int x=i;x<n;x+=stride){
        uint4 v=in[x];
        p[x]=v;
    }
    __threadfence_system();
 }
}
static void onepair(int i,int j,int n,int way,arena22::Mapping*book){
 const int guard=1024;
 int src=i,dst=j;
 if(way==3){src=j;dst=i;}
 V*from=book[src].p<V>(),*to=book[dst].p<V>();
 V base=287117u+13*i+24*j+39*way,change=base^0x4b38a29fu;
 int words=n/4,count=words+2*guard;int blocks=std::min(256,(n/16+127)/128);
 rt(cudaSetDevice(dst),"target");init22<<<128,256>>>(to,count,base);sync();
 rt(cudaSetDevice(src),"source");init22<<<128,256>>>(from,count,change);sync();
 rt(cudaSetDevice(i),"engine");
 cudaStream_t q;cudaEvent_t start,end;
 rt(cudaStreamCreateWithFlags(&q,cudaStreamNonBlocking),"stream");rt(cudaEventCreate(&start),"first");rt(cudaEventCreate(&end),"second");
 auto issue=[&](){
    auto a=(const uint4*)(from+guard);auto b=(uint4*)(to+guard);
    if(way==0||way==3)writer<0><<<blocks,128,0,q>>>(a,b,n/16);
    if(way==1)writer<1><<<blocks,128,0,q>>>(a,b,n/16);
    if(way==2)writer<2><<<blocks,128,0,q>>>(a,b,n/16);
 };
 issue();rt(cudaStreamSynchronize(q),"warm");
 double elapsed[5]={};int loops=n==1048576?4:16;
 for(int rep=0;rep<5;rep++){
     rt(cudaEventRecord(start,q),"start");
     for(int step=0;step<loops;step++)issue();
     rt(cudaEventRecord(end,q),"end");
     rt(cudaEventSynchronize(end),"elapsed");
     float ms=0;rt(cudaEventElapsedTime(&ms,start,end),"gpu time");
     elapsed[rep]=ms*1000./loops;
 }
 rt(cudaEventDestroy(start),"clean");rt(cudaEventDestroy(end),"clean");rt(cudaStreamDestroy(q),"clean");
 if(compare(dst,to,count,guard,words,base,change)||compare(src,from,count,0,0,change,change))throw std::runtime_error("cross direction guard mismatch");
 std::sort(elapsed,elapsed+5);
 if(!(elapsed[2]>0&&elapsed[2]<30000))throw std::runtime_error("latency limit");
 printf("%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%d\n",i,j,way,n,elapsed[0],elapsed[2],elapsed[4],n/(1000.*elapsed[2]),count*2);
 fflush(stdout);
}
int main(int argc,char**argv){
 try{
   int num=arena22::init(true);
   if(num!=8||argc!=2||std::strcmp(argv[1],"exact"))return 2;
   arena22::Mapping pool[8];
   for(int i=0;i<num;i++)pool[i].setup(i,num,4u<<20,true);
   puts("rank,other,path,bytes,best_us,med_us,worst_us,GBps,compared");
   for(int r=1;r<8;r++)for(int i=0;i<num;i++){
      int j=(i+r)%num;
      for(int size:{4096,40960,81920,1048576})for(int way:{0,1,2,3})onepair(i,j,size,way,pool);
   }
   for(int k=num-1;k>=0;k--)pool[k].release();
   return 0;
 }catch(const std::exception&e){fprintf(stderr,"stop %s\n",e.what());return 3;}
}
