// Compare complete attention buffers at odd strides with actual loaded binaries.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <dlfcn.h>
#include <cmath>
#include <cassert>
#include <cstring>
#include <algorithm>
#include <iostream>
#include <random>
#include <vector>
using namespace std;
using H=uint16_t;using C=uint8_t;
#define CK(A) do{int code=int(A);if(code){cerr<<"cuda status "<<code<<" at "<<__LINE__<<endl;exit(4);}}while(0)
template<class T>struct Buffer{
    vector<T> a;
    T*b;
    Buffer(size_t size,T zero):a(size,zero){CK(cudaMalloc(&b,size*sizeof(T)));}
    void copy(){CK(cudaMemcpy(b,a.data(),a.size()*sizeof(T),cudaMemcpyHostToDevice));}
    void load(){CK(cudaMemcpy(a.data(),b,a.size()*sizeof(T),cudaMemcpyDeviceToHost));}
    ~Buffer(){cudaFree(b);}
};
using Function=int(*)(const void*,const void*,const void*,const void*,const void*,const void*,void*,const void*,const void*,void*,
    int,int,int,int,int,int,int,int,int,int,int,int,int,int,int,int,int,float,cudaStream_t);
Function lookup(const char*path,const char*name){
    void*h=dlopen(path,RTLD_LOCAL|RTLD_NOW);
    if(!h){cerr<<"missing compiled check library"<<endl;exit(3);}
    auto op=(Function)dlsym(h,name);assert(op);
    return op;
}
struct Check {long long values=0,scratch=0;int calls=0;};
Check counter;
void compare(Function ref,Function test,int m,int z,int plan){
    int part=m==8?16:40,gp=z%2==0?128:64;
    int qt=512+(z%3)*8,qs=qt*8;
    int swr=528+(z%2)*16,glr=288+(z%3)*16;
    int sp=swr*32+256,gps=glr*gp+512;
    int nsw=5,ng=10,offset=z%3;
    mt19937 random(8107831+z+m*701);
    Buffer<H> q(m*qs,0);
    Buffer<C> sw(nsw*sp,0),gl(ng*gps,0);
    Buffer<int> a(m*128,-1),b(m*512,-1);
    Buffer<float> sink(8,0),cs(512*64,0);
    Buffer<long long> pos(m,0);
    for(auto&v:q.a)v=H(0x3d00+random()%822)|H((random()%2)<<15);
    for(auto&v:sink.a)v=z%4?float(int(random()%40)-20)*.12f:-INFINITY;
    for(auto&v:cs.a)v=float(int(random()%320)-160)*.01f;
    for(int j=0;j<m;j++)pos.a[j]=37+j;
    for(auto&v:a.a)v=int(random()%(nsw*32+21))-10;
    for(auto&v:b.a)v=int(random()%(ng*gp+123))-102;
    if(z%3==0)fill(b.a.begin(),b.a.end(),-1);
    if(z==0)fill(a.a.begin(),a.a.end(),-1);
    if(z==5){for(int j=0;j<m*512;j++)b.a[j]=(j%512);for(int j=0;j<m*128;j++)a.a[j]=j%128;}
    if(z==6){for(int j=0;j<m*512;j++)b.a[j]=(j%512)<33?j%512:-1;}
    if(z==7){fill(b.a.begin(),b.a.end(),0);fill(a.a.begin(),a.a.end(),0);}
    if(z==1)fill(a.a.begin()+31,a.a.end(),a.a[0]);
    if(z==3){a.a[5]=INT32_MAX;b.a[91]=INT32_MIN;}
    for(int j=0;j<nsw*32;j++){
        C*r=sw.a.data()+(j/32)*sp+(j%32)*swr;
        for(int k=0;k<512;k++)r[k]=(random()%124u)|((random()%2u)<<7);
        for(int k=512;k<528;k++)r[k]=random()%9+115;
    }
    for(int j=0;j<ng*gp;j++){
        C*r=gl.a.data()+(j/gp)*gps+(j%gp)*glr;
        for(int k=0;k<256;k++)r[k]=random()%256;
        for(int k=256;k<288;k++)r[k]=random()%61+1;
    }
    q.copy();a.copy();b.copy();sw.copy();gl.copy();cs.copy();sink.copy();pos.copy();
    Buffer<H> y(4096*(m+offset+1),9166u);
    Buffer<C> mid(m*part*8*1028+256,161);
    auto run=[&](Function op,int path){
        CK(op(q.b,sw.b,gl.b,a.b,b.b,sink.b,mid.b,pos.b,cs.b,y.b,m,qs,qt,32,sp,swr,gp,gps,glr,
              nsw,ng,1,m+offset+1,offset,512,part,path,1.f/sqrtf(512.f),nullptr));
        CK(cudaDeviceSynchronize());
        mid.load();y.load();
    };
    mid.copy();y.copy();run(ref,(m==4||m==8)?42:32);
    auto old=y.a;auto tmp=mid.a;
    fill(mid.a.begin(),mid.a.end(),161);
    fill(y.a.begin(),y.a.end(),9166u);
    mid.copy();y.copy();
    run(test,plan);
    if(old!=y.a||tmp!=mid.a){cerr<<"mismatch "<<m<<" "<<z<<" "<<plan<<endl;exit(19);}
    counter.values+=y.a.size();counter.scratch+=mid.a.size();counter.calls++;
}
int main(int argc,char**argv){
    assert(getenv("SM89_521") && string(getenv("SM89_521"))=="yes");
    bool mini=argc==2&&string(argv[1])=="mini";assert(mini||argc==1);
    int n;CK(cudaGetDeviceCount(&n));assert(n==1);
    cudaDeviceProp props{};CK(cudaGetDeviceProperties(&props,0));
    assert(props.major==8&&props.minor==9);
    size_t free,max;CK(cudaMemGetInfo(&free,&max));assert(free>(3300ull<<20));
    const char*lib="./libread523.so";
    Function a=lookup("../index25/libonesplit25.so","register25"),b=lookup(lib,"read521");
    void* l=dlopen(lib,RTLD_NOW|RTLD_LOCAL);assert(l);
    auto verify=(int(*)(unsigned*,cudaStream_t))dlsym(l,"decode521");assert(verify);
    Buffer<unsigned> err(2,0u);err.copy();CK(verify(err.b,nullptr));CK(cudaDeviceSynchronize());err.load();
    cout<<"scalar mismatches "<<err.a[0]<<" "<<err.a[1]<<endl;
    if(err.a[0]||err.a[1])return 21;
    for(int m=2;m<=8;m++){
        if(mini&&m!=4&&m!=8)continue;
        for(int z=0;z<8;z++){
            if(mini&&z!=2&&z!=3)continue;
            for(int path=0;path<16;path++){
                if(mini&&path!=7&&path!=15&&path!=1&&path!=4)continue;
                compare(a,b,m,z,path);
            }
        }
    }
    cout<<"verified attention "<<counter.calls<<" outputs "<<counter.values<<" partial "<<counter.scratch<<endl;
}
