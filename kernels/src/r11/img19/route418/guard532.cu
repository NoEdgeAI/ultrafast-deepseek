// Synthetic-only end-to-end checks for the original and replacement w2
// paths. All control words and mailboxes are isolated device allocations.
// There is no host consumer and no production address in this program.
#include <cuda_runtime.h>
#include "../experts22/finishmoe22.cuh"
#include <cassert>
#include <dlfcn.h>
#include <string>
#include <vector>
#include <random>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
using V=void*;
using S=cudaStream_t;
using U=uint32_t;
using B=uint16_t;
using Q=end22::U;
using Packet=end22::Params;
using Project=int(*)(V,V,V,V,V,V,V,int,int,int,int,int,S,const Packet*);
static void status(int c,int line){
    if(c){fprintf(stderr,"nonzero status %d line %d\n",c,line);std::exit(7);}
}
#define OK(a) status(int(a),__LINE__)
template<class T>struct Buffer{
    T *p=nullptr;
    std::vector<T> v;
    explicit Buffer(size_t count):v(count){OK(cudaMalloc(&p,v.size()*sizeof(T)));}
    void copy(){OK(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));}
    void get(){OK(cudaMemcpy(v.data(),p,v.size()*sizeof(T),cudaMemcpyDeviceToHost));}
    void fill(int byte){OK(cudaMemset(p,byte,v.size()*sizeof(T)));}
    ~Buffer(){OK(cudaFree(p));}
};
int main(int argc,char**argv){
    bool shorttest=argc==2 && std::string(argv[1])=="short";assert(shorttest||argc==1);
    assert(getenv("SM89_532") && std::string(getenv("SM89_532"))=="yes");
    assert(getenv("CUDA_VISIBLE_DEVICES") && std::string(getenv("CUDA_VISIBLE_DEVICES"))=="3");
    int devices;OK(cudaGetDeviceCount(&devices));assert(devices==1);
    cudaDeviceProp prop{};OK(cudaGetDeviceProperties(&prop,0));
    assert(prop.major==8 && prop.minor==9);
    size_t free,total;OK(cudaMemGetInfo(&free,&total));
    assert(free>(3750ull<<20));
    V a=dlopen("../route80/libdown115.so",RTLD_LOCAL|RTLD_NOW);
    V b=dlopen("./libcolumn532.so",RTLD_LOCAL|RTLD_NOW);assert(a&&b);
    auto ref=(Project)dlsym(a,"down115");auto next=(Project)dlsym(b,"column532");
    auto code=(int(*)(V,S))dlsym(b,"test532");
    auto validate=(int(*)(V,V,int,S))dlsym(b,"validate532");
    assert(ref&&next&&code&&validate);
    constexpr int PAD=32,MAX=8,NUM=384;
    Buffer<U> bad(12),sc(NUM*6400);
    bad.fill(0);OK(code(bad.p,nullptr));OK(cudaDeviceSynchronize());bad.get();
    for(int k=0;k<12;k++)if(bad.v[k]){fprintf(stderr,"code difference %d %u\n",k,bad.v[k]);return 2;}
    std::mt19937 rnd(357231);
    for(int j=0;j<NUM*6400;j++){
        if(j%6400>=5760){sc.v[j]=0;continue;}
        U z=0;
        for(int d=0;d<8;d++)z|=(1u+rnd()%15u)<<(d*4);
        sc.v[j]=z;
    }
    U saved=sc.v[0];
    sc.v[0]&=0xffffff0fu;sc.copy();bad.fill(0);
    OK(validate(sc.p,bad.p,NUM,nullptr));OK(cudaDeviceSynchronize());bad.get();
    assert(bad.v[0]==1);
    sc.v[0]=saved;sc.copy();bad.fill(0);
    OK(validate(sc.p,bad.p,NUM,nullptr));OK(cudaDeviceSynchronize());bad.get();assert(!bad.v[0]);
    volatile unsigned touch=0;
    Buffer<uint4> w(NUM*51200);
    for(auto&x:w.v)x=make_uint4(rnd(),rnd(),rnd(),rnd());
    w.copy();
    Buffer<B> x(MAX*6*320),raw(MAX*6*5120+2*PAD);
    Buffer<int> sorted(48),used(1),rows(8*48);
    Buffer<U> arrivals(40);
    Buffer<Q> shared(MAX*1280),out(MAX*1280+2*PAD),epochs(40),data(MAX*1280+2*PAD),spill(MAX*1280+2*PAD);
    for(auto&v:shared.v)v=(Q(rnd())&0x800f800fULL)|((Q(rnd())&0x800f800fULL)<<32)|0x3f003e003d003c00ULL;
    shared.copy();OK(cudaMemGetInfo(&free,&total));assert(free>(3072ull<<20));
    printf("codes 11796480 supported; free %zu MiB\n",free>>20);fflush(stdout);
    assert(next(x.p,w.p,sc.p,raw.p,rows.p,sorted.p,used.p,2,1,2,1,4,nullptr,nullptr)!=0);
    assert(next(x.p,w.p,sc.p,raw.p,rows.p,sorted.p,used.p,4,13,2,1,4,nullptr,nullptr)!=0);
    long long compared=0;int checks=0;
    for(int m=4;m<=8;m++){
        if(shorttest && m!=4&&m!=8)continue;
        int group=m==5?2:(m<7?8:4);
        std::vector<int> sizes=shorttest?std::vector<int>{m*4+1}:std::vector<int>{6,7,9,m*3+1,m*4+1,m*6};
        for(int n:sizes){
            used.v[0]=8*n;used.copy();
            std::fill(rows.v.begin(),rows.v.end(),6*m);
            for(int j=0;j<6*m;j++)rows.v[8*(j%n)+j/n]=j;
            for(int l=0;l<48;l++)sorted.v[l]=(l*173+n*29+41)%NUM;
            for(int l=0;l<n;l++)std::shuffle(rows.v.begin()+8*l,rows.v.begin()+8*(l+1),rnd);
            sorted.copy();rows.copy();
            for(auto&val:x.v){
                unsigned v=rnd();
                val=B((v&0x807f)|((109+(v>>8)%25)<<7));
                if((v>>10)%13==0)val=B(v&0x8000u);
            }
            x.copy();
            int scale=shorttest?2:(n%3+1);
            Packet pack{shared.p,out.p+PAD,arrivals.p,epochs.p,data.p+PAD,spill.p+PAD,bad.p,scale,0};
            auto invoke=[&](bool original,int variant){
                std::fill(epochs.v.begin(),epochs.v.end(),126);epochs.copy();
                arrivals.fill(0);raw.fill(0x71);out.fill(0x71);data.fill(0x71);spill.fill(0x71);bad.fill(0);
                Project fn=original?ref:next;
                OK(fn(x.p,w.p,sc.p,raw.p+PAD,rows.p,sorted.p,used.p,m,original?2:variant,2,1,group,nullptr,&pack));
                OK(cudaDeviceSynchronize());
                raw.get();out.get();epochs.get();arrivals.get();data.get();spill.get();bad.get();
                for(U v:bad.v)assert(v==0);
                for(U v:arrivals.v)assert(v==0);
                for(Q v:epochs.v)assert(v==127);
                for(int j=0;j<PAD;j++){
                    assert(raw.v[j]==0x7171u&&raw.v[PAD+6*m*5120+j]==0x7171u);
                    for(auto r:{&out,&data,&spill}){
                        assert(r->v[j]==0x7171717171717171ULL);
                        assert(r->v[PAD+m*1280+j]==0x7171717171717171ULL);
                    }
                }
            };
            invoke(true,0);
            auto gold=raw.v;auto sum=out.v;auto command=data.v;auto leftover=spill.v;
            for(int k=0;k<12;k++){
                if(shorttest&&k!=0&&k!=5&&k!=10&&k!=11)continue;
                invoke(false,k);
                if(gold!=raw.v||sum!=out.v||data.v!=command||spill.v!=leftover){
                    fprintf(stderr,"projection mismatch m=%d n=%d k=%d\n",m,n,k);return 21;
                }
                touch+=raw.v[m];checks++;compared+=(long long)(6*m*5120+m*5120)*2+2LL*m*1280*8;
            }
        }
    }
    printf("verified532 %d %lld\n",checks,compared);
}
