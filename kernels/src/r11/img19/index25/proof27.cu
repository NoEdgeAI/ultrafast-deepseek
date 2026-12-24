// Whole-buffer guards plus a CPU oracle at all context boundaries.
#include <cuda_runtime.h>
#include <cassert>
#include <algorithm>
#include <iostream>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <vector>
using namespace std;
#define CHECK27(call) do{int result=int(call);if(result){cerr<<"failure "<<result<<" line "<<__LINE__<<endl;exit(3);}}while(0)
template<typename T> struct Guard {
    vector<T> ref;
    T* data=nullptr;
    int n;
    explicit Guard(int n_,T start=0):ref(n_+34,start),n(n_){CHECK27(cudaMalloc(&data,sizeof(T)*(n+34)));}
    T& operator[](size_t p){assert(p<size_t(n));return ref[p+17];}
    T* at(){return data+17;}
    void upload(){CHECK27(cudaMemcpy(data,ref.data(),sizeof(T)*ref.size(),cudaMemcpyHostToDevice));}
    int check(){vector<T> v(n+34);CHECK27(cudaMemcpy(v.data(),data,sizeof(T)*v.size(),cudaMemcpyDeviceToHost));
        if(v!=ref){cerr<<"mismatch at "<<distance(ref.begin(),mismatch(ref.begin(),ref.end(),v.begin()).first)<<endl;exit(8);}
        return int(ref.size());
    }
    ~Guard(){cudaFree(data);}
};
using Launch=int(*)(const int*,const int*,const int*,const void*,int*,unsigned char*,int*,int*,int,int,int,int,int,int,int,cudaStream_t);
template<typename S>int64_t run(Launch fn,int& cases){
    int64_t comparisons=0;
    for(int scenario=0;scenario<144;scenario++){
        bool non=(scenario%2)==1;
        int n=non?7+((scenario>>1)&1):1+((scenario>>1)&7);
        int w=non?192:128;
        int masks[]={0,4,5,6};int k=non?masks[(scenario>>2)%4]:0;
        int block=16<<((scenario/17)%5),sz=1048576/block;
        int cap=(scenario%3==0)?n:(scenario%3==1)?4096:n+260;
        int seqs[]={n,n+2,127,128,133,191,4096,224000,504928,1000000,1048575,1048576};
        int end=seqs[(scenario*7+scenario/8)%12];
        bool reuse=(scenario%7==2);
        Guard<int> cu(2,0),seq(1,end),table(sz,0),map(cap,reuse?0:43),length(cap,75),cols(w*n,78977);
        Guard<S>slots(n,0);Guard<unsigned char>valid(cap,11);
        cu[1]=n;
        for(int j=0;j<sz;j++)table[j]=((j+43)*31)%sz;
        for(int j=0;j<n;j++)slots[j]=((j+scenario)%6==0)?-1:S(j*16);
        cu.upload();seq.upload();table.upload();map.upload();length.upload();cols.upload();slots.upload();valid.upload();
        CHECK27(fn(cu.at(),seq.at(),table.at(),slots.at(),reuse?nullptr:map.at(),valid.at(),cols.at(),length.at(),n,cap,block,sz,k,w,sizeof(S),nullptr));
        for(int j=0;j<cap;j++)length[j]=0;
        for(int j=0;j<n;j++){
            valid[j]=(slots[j]>=0);map[j]=0;
            int stop=non?end:end-n+j+1;
            int start=max(0,(non?end-n:stop)-128);
            int len=valid[j]?stop-start:0;
            if(non&&k&&n==7&&j<k&&len>=7&&len<=135)len-=7-k;
            length[j]=len;
            for(int c=0;c<w;c++){
                int pos=start+c;
                cols[w*j+c]=c<len?table[pos/block]*block+pos%block:-1;
            }
        }
        comparisons+=map.check()+length.check()+valid.check()+cols.check()+slots.check()+cu.check()+seq.check()+table.check();
        ++cases;
    }
    return comparisons;
}
int main(){
    int total;CHECK27(cudaGetDeviceCount(&total));assert(total==1);
    CHECK27(cudaSetDevice(0));void *lib=dlopen("./libsingle27.so",RTLD_NOW|RTLD_LOCAL);assert(lib);
    auto op=(Launch)dlsym(lib,"drive27");assert(op);
    int cases=0;
    auto x=run<int32_t>(op,cases);x+=run<int64_t>(op,cases);
    CHECK27(cudaDeviceSynchronize());cout<<"SWA ok "<<cases<<" values "<<x<<endl;
    return 0;
}

