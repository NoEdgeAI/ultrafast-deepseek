#include "wave.h"
#include "base.cuh"
#include <cstdio>
#include <algorithm>
#include <random>
#include <vector>
#include <cstring>
#include <chrono>
#include <cassert>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
using bf=__nv_bfloat16;
using tick=unsigned long long;
extern "C" int fabric(const void*,void*,void*,void*,void*,int,int,cudaStream_t,Plan,tick*);
extern "C" int striped(const void*,void*,void*,void*,void*,int,int,cudaStream_t,Plan,tick*);
extern "C" int advance(const void*,void*,void*,void*,void*,int,int,cudaStream_t,Plan,tick*);
extern "C" int lossless_ar(const void*,void*,void*,void*,void*,int,int,cudaStream_t,Plan,tick*);
tick* watch[8];
bool measuring=false;

using namespace std;
#include <unistd.h>
#include <sys/mman.h>
#include <sched.h>
#include <cerrno>
#define HOST_CHECK(call) do{cudaError_t code_=(call);if(code_!=cudaSuccess){fprintf(stderr,"host registration error %d %s at line %d\n",int(code_),cudaGetErrorString(code_),__LINE__);exit(2);}}while(0)
#include <chrono>
int placement=1;
const char* srcfile=nullptr;
bool stressed=false;
int pickcpu(int cpu){
    cpu_set_t set;
    CPU_ZERO(&set);CPU_SET(cpu,&set);
    if(sched_setaffinity(0,sizeof(set),&set)){perror("affinity");exit(1);}
    return cpu;
}
unsigned char *map_area(size_t n,int variant,int ndev){
    unsigned char* h=(unsigned char*)mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_SHARED|MAP_ANONYMOUS,-1,0);
    if(h==MAP_FAILED){perror("mmap");exit(1);}
    madvise(h,n,MADV_NOHUGEPAGE);
    int lead=ndev==8?112:18;
    if(!placement){
        pickcpu(lead);memset(h,0,n);
    }else{
        // Native header is written by rank 0. Experimental header is on rank 2.
        pickcpu(variant?lead:18);
        memset(h,0,variant?offsetof(Region,inputs):hostshm::HEADER_BYTES);
        for(int r=0;r<ndev;r++){
            pickcpu(r<2?18:lead);
            if(variant)memset(((Region*)h)->inputs[r],0,WIDTH);
            else for(int off:{r,r+ndev,r+2*ndev+2})
                memset(h+hostshm::HEADER_BYTES+off*WIDTH,0,WIDTH);
        }
        pickcpu(lead);memset(h,0,n);
    }
    HOST_CHECK(cudaHostRegister(h,n,cudaHostRegisterMapped|cudaHostRegisterPortable));
    for(int i=0;i<ndev;i++){
        HOST_CHECK(cudaSetDevice(i));
        void *d=nullptr;
        HOST_CHECK(cudaHostGetDevicePointer(&d,h,0));
        if(d!=h){fprintf(stderr,"non-unified mapping\n");exit(2);}
    }
    return h;
}
unsigned char *control_,*experiment_;

extern "C" int wave_run(const void*,void*,void*,void*,void*,int,int,cudaStream_t,Plan);
#define CUDA(call) do{int err=(int)(call);if(err){fprintf(stderr,"status %d at %d %s\n",err,__LINE__,cudaGetErrorString((cudaError_t)err));exit(2);}}while(0)
template<int N>
int baseline(const bf* x,bf* y,unsigned char* mem,unsigned* seq,int rank,int size,cudaStream_t st) {
    using V=hostshm::Vec<bf,8>;
    CUDA(cudaMemcpyAsync(mem+hostshm::HEADER_BYTES+WIDTH*(2*N+2+rank),x,size,cudaMemcpyDeviceToHost,st));
    hostshm::twoshot_dma<bf,8,N><<<1,1024,0,st>>>((const V*)x,(V*)y,mem,seq,rank,size/16,WIDTH,5000000000ULL);
    return int(cudaGetLastError());
}
int nr=2,nrep=5,loops=6,batch=16;
constexpr int MAXB=20;
bf *x[8],*y[8],*experts[8],*sharedval[8],*mid[8];
int variant=0;
extern "C" int transfer14(const void*,const void*,void*,void*,unsigned*,int,int,cudaStream_t,Plan,int);
extern "C" int dispatch_trial(const void*,const void*,void*,void*,void*,void*,unsigned*,int,int,cudaStream_t,Plan,int);
unsigned* seq[8];cudaStream_t st[8];cudaGraphExec_t ex[8];cudaGraph_t graph[8];
cudaEvent_t start[8],endtime_[8];
unsigned char* shared_;
vector<bf> expected;
constexpr int slot=WIDTH/2;
constexpr int bytes=hostshm::HEADER_BYTES+WIDTH*26;
void initialize(){
    int cards=0;CUDA(cudaGetDeviceCount(&cards));
    if(cards!=nr||(nr!=2&&nr!=8))abort();
    control_=map_area(bytes,0,nr);
    experiment_=map_area(bytes,1,nr);
    FILE *src=srcfile?fopen(srcfile,"rb"):nullptr;
    if(srcfile&&!src){perror("input");exit(2);}
    vector<bf> temp(40960);

    mt19937 rng(52922);normal_distribution<float>d(0,1);
    vector<float> sum(slot*MAXB,0);
    for(int i=0;i<nr;i++){
        CUDA(cudaSetDevice(i));
        CUDA(cudaStreamCreateWithFlags(&st[i],cudaStreamNonBlocking));
        CUDA(cudaMalloc(&x[i],WIDTH*MAXB));CUDA(cudaMalloc(&y[i],WIDTH*MAXB));
        CUDA(cudaMalloc(&watch[i],MAXB*8*sizeof(tick)));CUDA(cudaMalloc(&seq[i],512));CUDA(cudaEventCreate(&start[i]));CUDA(cudaEventCreate(&endtime_[i]));
        vector<bf> a(slot*MAXB);
        vector<bf> exdata(slot*MAXB*6),residual(slot*MAXB);
        CUDA(cudaMalloc(&experts[i],WIDTH*MAXB*6));CUDA(cudaMalloc(&sharedval[i],WIDTH*MAXB));CUDA(cudaMalloc(&mid[i],WIDTH*MAXB));
        if(src){
            for(int q=0;q<MAXB;q++){
                if(fread(temp.data(),2,40960,src)!=40960){perror("read");exit(2);}
                memcpy(a.data()+q*slot,temp.data(),81920);
            }
        }
        for(int j=0;j<slot*MAXB;j++){
            float val=d(rng);
            if(j%20==0)val*=float(1<<(i%6));
            if(j%20==1)val=(i%2==1?-1.f:1.f);
            if(j%20==2)val=(i%3==1?1.f/256:1.f);
            if(!src||j%slot>=40960)a[j]=__float2bfloat16_rn(val);
            if(stressed && j%257==0)a[j]=__float2bfloat16_rn(ldexpf(val,(j%71)-35));
            int pos=j%slot, off=j/slot;
            if(pos>=40960)continue;
            float total=0.;
            for(int k=0;k<6;k++){
                float m=d(rng);
                if(stressed && j%173==0)m=ldexpf(m,(k*7)-21);
                bf z=__float2bfloat16_rn(m);
                exdata[off*slot*6+pos/5120*6*5120+k*5120+pos%5120]=z;
                total+=float(z);
            }
            residual[j]=a[j];
            a[j]=__float2bfloat16_rn(float(__float2bfloat16_rn(total))+float(residual[j]));
            sum[j]+=float(a[j]);
        }
        CUDA(cudaMemcpy(x[i],a.data(),WIDTH*MAXB,cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(experts[i],exdata.data(),WIDTH*MAXB*6,cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(sharedval[i],residual.data(),WIDTH*MAXB,cudaMemcpyHostToDevice));
    }
    if(src)fclose(src);
    for(auto v:sum)expected.push_back(__float2bfloat16_rn(v));
}
Plan variants_[9];
#include "pair.cuh"
void run(Plan p,int aff,vector<int> rows){
    if(p.algorithm==90)memset(control_,0,bytes);
    shared_=p.algorithm<0?control_:experiment_;
    memset(shared_,0,bytes);
    for(int i=0;i<nr;i++){
        CUDA(cudaSetDevice(i));CUDA(cudaMemsetAsync(seq[i],0,256,st[i]));
        CUDA(cudaStreamSynchronize(st[i]));
        CUDA(cudaMemsetAsync(devices[i].out,0x5a,ACTIV*batch,st[i]));CUDA(cudaStreamSynchronize(st[i]));
        cost18::set(i);CUDA(cudaStreamSynchronize(st[i]));
        CUDA(cudaStreamBeginCapture(st[i],cudaStreamCaptureModeThreadLocal));
        for(int j=0;j<batch;j++){
            auto* a=x[i]+slot*j;auto* b=y[i]+slot*j;
            int nrows=rows[j%rows.size()];
            int size=10240*nrows;
            if(!reader){
                if(variant==0)CUDA(advance(a,b,shared_,shared_,seq[i],i,size,st[i],p,nullptr));
                else CUDA(dispatch_trial(experts[i]+j*slot*6,sharedval[i]+j*slot,b,a,mid[i]+j*slot,shared_,seq[i],i,size,st[i],p,2));
            }else{
                cost18::reduce(i,j,a,b,size,p);
            }
            project16(b,nrows,i,j,variant);
            cost18::step(i,j,b,nrows);
        }
        CUDA(cudaStreamEndCapture(st[i],&graph[i]));
        CUDA(cudaGraphInstantiate(&ex[i],graph[i],0));
        CUDA(cudaGraphUpload(ex[i],st[i]));CUDA(cudaStreamSynchronize(st[i]));
    }
    vector<float> times;
    for(int j=-2;j<nrep;j++){
        for(int i=0;i<nr;i++){
            CUDA(cudaSetDevice(i));
            CUDA(cudaEventRecord(start[i],st[i]));
            for(int z=0;z<loops;z++)CUDA(cudaGraphLaunch(ex[i],st[i]));
            CUDA(cudaEventRecord(endtime_[i],st[i]));
        }
        float result=0;
        for(int i=0;i<nr;i++){
            CUDA(cudaSetDevice(i));CUDA(cudaStreamSynchronize(st[i]));float elapsed;
            CUDA(cudaEventElapsedTime(&elapsed,start[i],endtime_[i]));
            result=max(result,elapsed*1000/(loops*batch));
        }
        if(j>=0)times.push_back(result);
        if(p.algorithm>=0){
            for(int i=0;i<nr;i++)if(((Region*)shared_)->fault[i].v){
                fprintf(stderr,"deadline device %d stage %llu\n",i,((Region*)shared_)->fault[i].v);exit(3);
            }
        }
    }
    vector<bf> b(WIDTH*batch/2);
    vector<tick> timeline(batch*8);
    vector<float> t[6];
    for(int i=0;i<nr;i++){
        CUDA(cudaSetDevice(i));CUDA(cudaMemcpy(b.data(),y[i],WIDTH*batch,cudaMemcpyDeviceToHost));
        for(int j=0;j<batch;j++){
            int bytes=rows[j%rows.size()]*10240;
            if(memcmp(b.data()+slot*j,expected.data()+slot*j,bytes)){
                for(int t=0;t<bytes/2;t++)if(memcmp(b.data()+slot*j+t,expected.data()+slot*j+t,2)){
                    fprintf(stderr,"mismatch %d %d %d %f %f\n",i,j,t,float(b[slot*j+t]),float(expected[slot*j+t]));exit(4);
                }
            }
        }
        if(measuring){
            CUDA(cudaMemcpy(timeline.data(),watch[i],batch*8*sizeof(tick),cudaMemcpyDeviceToHost));
            for(int q=1;q<batch;q++){
                for(int seg=0;seg<6;seg++){
                    auto a=timeline[q*8+seg],b1=timeline[q*8+seg+1];
                    if(b1<a||b1-a>2000000000ULL){fprintf(stderr,"bad timestamp %d %d %d %llu %llu\n",i,q,seg,a,b1);exit(5);}
                    t[seg].push_back(float(b1-a)*.001f);
                }
            }
        }
        check16(i,rows[0],variant);cost18::check(i,rows[0]);
        CUDA(cudaGraphExecDestroy(ex[i]));CUDA(cudaGraphDestroy(graph[i]));
    }
    sort(times.begin(),times.end());

    const int ncol=variant==6?1792+4096:384+576+5120;

    printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%.4f,%.4f,%.4f,%d,%d\n",nr,rows[0],roundID,cost18::test,cost18::phase,
           reader,cost18::count,cost18::down,blocks,times.front(),times[times.size()/2],times.back(),
           ncol*rows[0]*batch*nr,cost18::with_moe?rows[0]*6*5120*batch*nr:0);
    fflush(stdout);
}
int main(int argc,char**argv){
    if(argc!=6)return 1;
    nr=atoi(argv[1]);if(nr!=2&&nr!=8)return 1;
    int mode=atoi(argv[2]);if(mode<0||mode>2)return 1;
    cost18::decay=atoi(argv[4]);cost18::amount=atoi(argv[5]);
    nrep=mode==0?3:mode==1?5:7;loops=mode==0?3:mode==1?4:6;
    batch=MAXB;stressed=true;initialize();pickcpu(10);fixtures();cost18::bind();
    puts("nr,width,trial,candidate,order,reader,hints,down,ctas,min_us,median_us,max_us,checks,expert_checks");
    int grid[5]={3,4,6,8,8};
    int current=-1,m,round,index,sample,amount,dn,n,alg,pace,tune;
    while(scanf("%d%d%d%d%d%d%d%d%d%d",&m,&round,&index,&sample,&amount,&dn,&n,&alg,&pace,&tune)==10){
        assert(m>=4&&m<=8&&n>=32&&n<=256&&round>=0&&round<10);
        assert(amount>=-1&&amount<=5&&dn>=0&&dn<=std::max(0,amount));
        assert((alg==41&&(pace==1||pace==2))||(alg==44&&pace>=2400&&pace<=8100));
        assert(tune==1||tune==2);
        int key=round*10+m;
        auto plan=Plan{nr,0,grid[m-4],pace,256,alg,tune};
        if(current!=key){
           current=key;
           cost18::fixture(argv[3],m,round);
           cost18::test=-1;cost18::phase=-1;cost18::count=-1;cost18::down=0;
           roundID=round;variant=0;reader=0;blocks=0;
           run(plan,1,{m});
        }
        cost18::test=index;cost18::phase=sample;cost18::count=amount;cost18::down=dn;
        variant=0;reader=7;blocks=n;mask=m==4?47:63;
        run(plan,1,{m});
    }
    return 0;
}
