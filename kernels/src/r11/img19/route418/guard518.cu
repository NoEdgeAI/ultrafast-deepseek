// Scratch-only binary conformance. These two representations are never
// interchangeable. No CUDA memory is mapped from another process.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdint>
#include <cassert>
#include <dlfcn.h>
#include <vector>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <random>
using H=uint16_t;using V=void*;using S=cudaStream_t;
using Build=int(*)(V,V,V,int,int,S);
using Project=int(*)(V,V,V,int,int,int,S);
using Expand=int(*)(V,V,int,int,S);
#define OK(x) do {int rc=(int)(x);if(rc){fprintf(stderr,"stage line %d status %d\n",__LINE__,rc);return 3;}}while(0)
constexpr int K=5120,W=16384,CAP=W+1568,PAD=96;
void *alloc(size_t bytes){
    void* p=nullptr;
    if(cudaMalloc(&p,bytes)!=cudaSuccess)std::exit(12);
    return p;
}
int main(int argc,char**argv){
    assert(getenv("SM89_513")&&strcmp(getenv("SM89_513"),"on")==0);
    assert(getenv("CUDA_VISIBLE_DEVICES")&&!strcmp(getenv("CUDA_VISIBLE_DEVICES"),"3"));
    bool mini=argc>1;
    int devices=0;OK(cudaGetDeviceCount(&devices));assert(devices==1);
    cudaDeviceProp hw{};OK(cudaGetDeviceProperties(&hw,0));assert(hw.major==8&&hw.minor==9);
    size_t avail,total;OK(cudaMemGetInfo(&avail,&total));// Preserve the original 4,400 MiB gate net of the single removed
    // 175.31 MiB device allocation. No concurrent work uses the arena.
    printf("free before %zu MiB\n",avail>>20);fflush(stdout);
    if(avail+size_t(CAP)*K*2<=(4400ull<<20))return 21;
    S s;OK(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    V change=dlopen("./libroute518.so",RTLD_NOW|RTLD_LOCAL);assert(change);
    auto route=(int(*)(V,V,V,V,int,int,int,S))dlsym(change,"route518");assert(route);
    V old=dlopen("../route80/libtiles162.so",RTLD_NOW|RTLD_LOCAL);
    V lib=dlopen("./libplanes513.so",RTLD_NOW|RTLD_LOCAL);assert(lib&&old);
    auto build=(Build)dlsym(lib,"prepare_head");auto orig=(Build)dlsym(old,"prepare_head");
    auto full=(Project)dlsym(lib,"project15");auto ref=(Project)dlsym(old,"project15");
    auto alt=(Project)dlsym(lib,"test513");auto unpack=(Expand)dlsym(lib,"expand15");
    auto rounded=(Expand)dlsym(lib,"recover513");assert(build&&orig&&ref&&full&&alt&&unpack&&rounded);
    auto*left=(H*)alloc(8*K*2);V w=alloc(CAP*K*2);V copy=w; // raw input is dead after the checked packing synchronization
    auto*p=(char*)alloc(size_t(CAP)*8320);auto*f=(char*)alloc(size_t(CAP)*8320);
    auto*oa=(H*)alloc((8*W+2*PAD)*2);auto*ob=(H*)alloc((8*W+2*PAD)*2);V err=alloc(8);
    size_t later;OK(cudaMemGetInfo(&later,&total));
    printf("free after %zu MiB\n",later>>20);fflush(stdout);
    if(later<(3764ull<<20))return 22;
    const int bytes=CAP*8320;
    auto prepare=[&](Build func,V dest,int n){
        unsigned counts[2];
        if(cudaMemsetAsync(err,0,8,s)||cudaMemsetAsync(dest,0,bytes,s))return true;
        if(func(w,dest,err,n,bytes,s))return true;
        if(cudaMemcpyAsync(counts,err,8,cudaMemcpyDeviceToHost,s)||cudaStreamSynchronize(s))return true;
        return bool(counts[0]||counts[1]);
    };
    assert(alt(left,p,oa,4,16384,6,s)!=0 && alt(left,p,oa,7,14400,0,s)!=0);
    assert(alt(left,p,oa,1,16384,0,s)!=0 && alt(left,p,oa,7,16384,18,s)!=0);
    // err is reused as the single scalar selector only while no packing is in flight.
    assert(route(left,p,ob,err,8,16384,W,s)==-151);
    assert(route(left,p,ob,err,7,16160,W,s)==-151);
    assert(route(left,p,ob,err,7,16384,W-16,s)==-151);
    assert(route(left,p+16,ob,err,7,16384,W,s)==-152);
    assert(route(left,p,ob+1,err,7,16384,W,s)==-152);
    assert(route(left,p,left,err,7,16384,W,s)==-153);
    int played=0;
    std::mt19937 gen(728781);
    std::vector<H> source(CAP*K),wanted(CAP*K),seen(CAP*K),x(8*K);
    std::vector<H> a(8*W+2*PAD),b(a.size());
    for(auto&v:x)v=H((gen()&0x807fu)|((118+gen()%18)<<7));
    OK(cudaMemcpyAsync(left,x.data(),x.size()*2,cudaMemcpyHostToDevice,s));
    // At the limit, the last rank stores an unaligned original view of
    // 16,160 valid rows and 14,592 valid rows after its 1,568-row shift.
    std::vector<int> offsets=mini?std::vector<int>{1568}:std::vector<int>{0,224,448,672,896,1120,1344,1568};
    long long verified=0,words=0;int calls=0;
    for(int off:offsets){
        int valid=off==1568?14592:W;
        std::vector<H> reference0,reference8;
        int n=off+valid;assert(n<=CAP&&n>=16160);
        for(int r=0;r<n;r++)for(int j=0;j<K;j++){
            unsigned t=gen();
            bool edge=(j/16)%7==0;
            unsigned mag=(edge?(t&4095):2048+(t&2047));
            source[r*K+j]=H((t&0x8000u)|0x3000u|mag);
        }
        std::fill(source.begin()+n*K,source.end(),0);
        OK(cudaMemcpyAsync(w,source.data(),source.size()*2,cudaMemcpyHostToDevice,s));
        assert(!prepare(build,p,n));
        assert(!unpack(p,copy,n,off+W,s));
        OK(cudaMemcpyAsync(seen.data(),copy,(off+W)*K*2,cudaMemcpyDeviceToHost,s));
        OK(cudaStreamSynchronize(s));
        assert(std::equal(source.begin(),source.begin()+(off+W)*K,seen.begin()));
        verified+=static_cast<long long>(off+W)*K;
        for(int mid:{0,7,8}){
            for(int j=0;j<n*K;j++)wanted[j]=mid?H((source[j]&0xfff0)|mid):source[j];
            std::fill(wanted.begin()+n*K,wanted.end(),0);
            OK(cudaMemcpyAsync(w,wanted.data(),wanted.size()*2,cudaMemcpyHostToDevice,s));
            assert(!prepare(orig,f,n));
            auto*prior=f+off*8320;auto*current=p+off*8320;
            if(mid){
                OK(rounded(current,copy,valid,mid,s));
                OK(cudaMemcpyAsync(seen.data(),copy,W*K*2,cudaMemcpyDeviceToHost,s));OK(cudaStreamSynchronize(s));
                assert(std::equal(seen.begin(),seen.begin()+W*K,wanted.begin()+off*K));
                verified+=static_cast<long long>(W)*K;
            }
            for(int m=2;m<=8;m++){
                if(mid&&m!=7)continue;
                if(mini&&m!=4&&m!=7)continue;
                OK(cudaMemsetAsync(oa,0x53,a.size()*2,s));
                OK(ref(left,prior,oa+PAD,m,valid,W,s));
                OK(cudaMemcpyAsync(a.data(),oa,a.size()*2,cudaMemcpyDeviceToHost,s));
                if(m==7&&mid!=7){
                    OK(cudaStreamSynchronize(s));
                    if(mid==0)reference0=a;
                    if(mid==8)reference8=a;
                }
                int first=mid==7?6:(mid?12:0);
                for(int op=first;op<first+6+int(!mid);op++){
                    OK(cudaMemsetAsync(ob,0x53,b.size()*2,s));
                    if(!mid&&op==6)OK(full(left,current,ob+PAD,m,valid,W,s));
                    else OK(alt(left,current,ob+PAD,m,valid,op,s));
                    OK(cudaMemcpyAsync(b.data(),ob,b.size()*2,cudaMemcpyDeviceToHost,s));OK(cudaStreamSynchronize(s));
                    if(a!=b){printf("projection differed %d %d %d %d\n",off,m,mid,op);return 9;}
                    assert(std::all_of(b.begin(),b.begin()+PAD,[](H t){return t==0x5353;}));
                    assert(std::all_of(b.begin()+PAD+m*W,b.end(),[](H t){return t==0x5353;}));
                    calls++;words+=m*W;
                }
            }
            if(!mid){
                // Validate the overlapping original 16160-column graph.
                for(int m:{4,7}){
                    OK(ref(left,f,oa,m,16160,16160,s));OK(full(left,p,ob,m,16160,16160,s));
                    OK(cudaMemcpyAsync(a.data(),oa,m*16160*2,cudaMemcpyDeviceToHost,s));
                    OK(cudaMemcpyAsync(b.data(),ob,m*16160*2,cudaMemcpyDeviceToHost,s));OK(cudaStreamSynchronize(s));
                    assert(std::equal(a.begin(),a.begin()+m*16160,b.begin()));calls++;words+=m*16160;
                }
            }
        }
        assert(!reference0.empty()&&reference0.size()==reference8.size()&&reference0!=reference8);
        OK(cudaStreamSynchronize(s));
        cudaGraph_t graph=nullptr;
        cudaGraphExec_t active=nullptr;
        OK(cudaMemsetAsync(err,0,8,s));
        OK(route(left,p+off*8320,ob+PAD,err,7,valid,W,s));
        OK(cudaStreamSynchronize(s));
        OK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        OK(route(left,p+off*8320,ob+PAD,err,7,valid,W,s));
        OK(cudaStreamEndCapture(s,&graph));
        OK(cudaGraphInstantiate(&active,graph,nullptr,nullptr,0));
        for(unsigned code:std::vector<unsigned>{0,1,1,0,2,1,0,0xffffffffu}){
            OK(cudaMemcpyAsync(err,&code,4,cudaMemcpyHostToDevice,s));
            OK(cudaMemsetAsync(ob,0x53,b.size()*2,s));
            OK(cudaGraphLaunch(active,s));
            OK(cudaMemcpyAsync(b.data(),ob,b.size()*2,cudaMemcpyDeviceToHost,s));
            OK(cudaStreamSynchronize(s));
            if((code==1?reference8:reference0)!=b)return 83;
            played++;
        }
        OK(cudaGraphExecDestroy(active));
        OK(cudaGraphDestroy(graph));
    }
    // A source outside of the represented exponent range must be rejected,
    // including a packet whose exception bitmap is too long. No out-of-range
    // index may be used, even in this deliberately declined preparation.
    OK(cudaMemsetAsync(w,0,16*K*2,s));assert(prepare(build,p,16));
    OK(cudaStreamSynchronize(s));
    for(V t:std::vector<V>{w,left,p,f,oa,ob,err})OK(cudaFree(t));
    OK(cudaStreamDestroy(s));
    printf("replayed518 %d\n",played);
    printf("checked513 %d %lld %lld\n",calls,words,verified);
}
