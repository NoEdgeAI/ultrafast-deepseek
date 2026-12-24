#include "read.cuh"
#include <map>
#include <tuple>
extern "C" int anticipate16b(const void*,const void*,void*,void*,unsigned*,int,int,cudaStream_t,Plan,int,const WarmList*,int,int,const int*);
extern "C" int mx(const void*,const void*,const void*,const void*,void*,int,int,int,int,int,cudaStream_t);
extern "C" int multi(const void*,const void*,const void*,void*,int,int,int,int,cudaStream_t);
extern "C" int output14(const void*,void*,int,int,int,cudaStream_t);
constexpr int PKT=8*1024*1024;
constexpr int SLOT=PKT*4;
constexpr int ACTIV=256*1024;
constexpr int PROJA=5120*1792,PROJB=1280*4096;
constexpr int GATE=384*5120*2,UP=5120*576,DN=288*5120;
struct Input {
    unsigned char *w,*out,*scratch;
};
Input devices[8];
static std::map<std::tuple<int,int,int>,std::vector<unsigned char>> references;
int reader=0,blocks=0,mask=0,roundID=0;
__global__ void fill16(unsigned *w,int words,unsigned seed){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    for(int j=i;j<words;j+=blockDim.x*gridDim.x){
        unsigned v=seed+j+0x9e3779b9;
        v=(v^(v>>16))*0x21f0aaad;
        v=(v^(v>>15))*0x735a2d97;
        v=v^(v>>15);
        // Keep both BF16 interpretations and all E4M3 elements finite.
        w[j]=(v&0x81078107u)|0x3c303c30u;
    }
}
void fixtures(){
    for(int i=0;i<nr;i++){
        CUDA(cudaSetDevice(i));
        CUDA(cudaMemsetAsync(seq[i]+80,255,4,st[i]));
        auto& g=devices[i];
        CUDA(cudaMalloc(&g.w,MAXB*SLOT));CUDA(cudaMalloc(&g.out,MAXB*ACTIV));CUDA(cudaMalloc(&g.scratch,256*1024));
        fill16<<<1024,256,0,st[i]>>>((unsigned*)g.w,MAXB*SLOT/4,314159+i);
        for(int j=0;j<MAXB;j++)CUDA(cudaMemsetAsync(g.w+j*SLOT+PROJA+PROJB,119,SLOT-(PROJA+PROJB),st[i]));
        CUDA(cudaStreamSynchronize(st[i]));
    }
}
WarmList desired(const unsigned char*base,int family,int which){
    WarmList warm={};
    auto add=[&](const unsigned char*p,int n){auto&r=warm.span[warm.count++];r.address=p;r.bytes=n;r.pad=0;};
    int size=family==6?PROJA:GATE;
    if(which&1)add(base,size);
    if(which&2)add(base+size,family==6?PROJB:UP);
    if((which&4)&&family==0)add(base+GATE+UP,DN);
    if(which&8)add(base+PROJA+PROJB,(family==6?PROJA+PROJB:UP+DN)/32);
    // Synthetic whole-expert layouts are only hints. The following
    // projection benchmark conservatively assumes that every extra hint misses.
    if(!family && (which>>4)>0){
        int extra=which>>4;
        for(int i=0;i<extra;i++)add(base+PKT*2+i*1638400,1638400);
        warm.unused=extra;
    }
    if(family==6&&(which>>4)>0){
        int extra=which>>4;
        assert(extra==1||extra==2);
        if(extra==2)add(base+PKT*2+4194304,5242880);
        add(base+PKT*2,4194304);
        warm.unused=extra;
    }
    assert(warm.count<=8);
    return warm;
}
void project16(const bf*y,int m,int rank,int j,int family){
    const auto& g=devices[rank];auto stream=st[rank];
    auto w=g.w+j*SLOT;
    auto v=w+PROJA+PROJB;
    auto z=g.out+j*ACTIV;
    if(family==6){
        CUDA(mx(y,nullptr,w,v,z,m,1792,5120,16,1,stream));
        CUDA(mx(y,nullptr,w+PROJA,v+PROJA/32,z+65536,m,4096,1280,8,1,stream));
    }else{
        CUDA(multi(y,w,nullptr,g.scratch,m,384,5120,16,stream));
        CUDA(output14(g.scratch,z,m,384,32,stream));
        CUDA(mx(y,nullptr,w+GATE,v,z+65536,m,576,5120,16,1,stream));
        CUDA(mx(y,nullptr,w+GATE+UP,v+UP/32,z+131072,m,5120,288,4,1,stream));
    }
}
void check16(int rank,int rows,int family){
    auto key=std::make_tuple(rank,rows,family);
    auto& buf=references[key];
    std::vector<unsigned char> actual(ACTIV*batch);
    CUDA(cudaMemcpy(actual.data(),devices[rank].out,ACTIV*batch,cudaMemcpyDeviceToHost));
    if(buf.empty()){assert(reader==0);buf=std::move(actual);}
    else if(actual!=buf){
        auto mismatch=std::mismatch(buf.begin(),buf.end(),actual.begin()).first-buf.begin();
        fprintf(stderr,"projection discrepancy rank %d rows %d mode %d byte %ld\n",rank,rows,reader,long(mismatch));exit(19);
    }
}
