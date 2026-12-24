// Read-only pinned memory lookup. Deliberately mix GPU/host rows in one
// warp schedule, exercise both ID types, invalid IDs and adjacent guards.
#include <cuda_runtime.h>
#include <iostream>
#include <cassert>
#include <algorithm>
#include <cstring>
#include <dlfcn.h>
#include <cstdint>
#include <vector>
#include <random>
using namespace std;
using H=uint16_t;
using Start=int(*)(const void*,void**);
using Lookup=int(*)(const void*,const void*,const int*,const void*,void*,int,int,int,int,int,cudaStream_t);
#define V(x) do{int result=int(x);if(result!=0){cerr<<"error "<<result<<" line "<<__LINE__<<endl;exit(2);}}while(0)
constexpr int N=129280;
constexpr int W=5120;
constexpr int hot=8192;
template<class T>struct Device{
 T*data=nullptr;
 Device(size_t n){V(cudaMalloc(&data,n*sizeof(T)));}
 ~Device(){cudaFree(data);}
};
template<class T>long check(Lookup fn,H*host,H*gpu,vector<int>&index,Device<int>&mapping,Device<H>&fast,int&iters){
    vector<T>ids(8);
    vector<H>out(8*W+32);
    Device<H>dst(out.size());
    Device<T>words(8);
    mt19937 gen(32948);
    long checks=0;
    for(int clean=0;clean<2;clean++)for(int cached=0;cached<2;cached++)
       for(int n=1;n<=8;n++)for(int tile:{32,64,128,160,320}){
        for(auto &id:ids)id=T(gen()%N);
        ids[n-1]=(n%4==0)?N:(n%4==1?0:(n%4==2?N-1:T(-1)));
        if(n>1)ids[0]=T((gen()%hot)*7);
        if(n>4){ids[1]=128799;ids[2]=-453;}
        if(n==8&&sizeof(T)==8)ids[7]=T((1ULL<<33)+79);
        V(cudaMemcpy(words.data,ids.data(),sizeof(T)*n,cudaMemcpyHostToDevice));
        V(cudaMemset(dst.data,99,out.size()*sizeof(H)));
        V(fn(words.data,gpu,cached?mapping.data:nullptr,cached?fast.data:nullptr,dst.data+16,n,cached?hot:0,sizeof(T),tile,clean,nullptr));
        V(cudaMemcpy(out.data(),dst.data,out.size()*sizeof(H),cudaMemcpyDeviceToHost));
        for(int i=0;i<int(out.size());i++){
            int row=(i-16)/W;
            H expected=0x6363;
            if(i>=16&&i<16+n*W){
                auto token=ids[row];
                expected=token>=0&&token<N?host[token*W+(i-16)%W]:0;
                if(clean&&expected==32768)expected=0;
            }
            if(out[i]!=expected){cerr<<"guard mismatch "<<n<<" "<<i<<endl;exit(6);}
            ++checks;
        }
        ++iters;
       }
    return checks;
}
int main(){
  int n;V(cudaGetDeviceCount(&n));assert(n==1);V(cudaSetDevice(0));
  void*lib=dlopen("./libembed29.so",RTLD_NOW|RTLD_LOCAL);assert(lib);
  auto setup=(Start)dlsym(lib,"bind_rows29");auto fn=(Lookup)dlsym(lib,"load_rows29");assert(setup&&fn);
  H*host;void*addr=nullptr;
  V(cudaHostAlloc(&host,(size_t)N*W*sizeof(H),cudaHostAllocMapped));
  for(size_t i=0;i<size_t(N)*W;i++)host[i]=H((i*33147+2011)%65536);
  for(size_t i=0;i<size_t(N)*W;i+=293)host[i]=32768;
  V(setup(host,&addr));assert(addr);
  vector<int> index(N,-1);vector<H>rows(hot*W);
  for(int j=0;j<hot;j++){
    int token=j*7;index[token]=j;
    memcpy(rows.data()+j*W,host+token*W,W*sizeof(H));
  }
  Device<int>map(N);Device<H>fast(hot*W);
  V(cudaMemcpy(map.data,index.data(),N*sizeof(int),cudaMemcpyHostToDevice));
  V(cudaMemcpy(fast.data,rows.data(),rows.size()*sizeof(H),cudaMemcpyHostToDevice));
  int tests=0;
  auto x=check<int32_t>(fn,host,(H*)addr,index,map,fast,tests);
  x+=check<int64_t>(fn,host,(H*)addr,index,map,fast,tests);
  V(cudaDeviceSynchronize());V(cudaFreeHost(host));
  cout<<"embedding verified "<<tests<<" comparisons "<<x<<endl;
}

