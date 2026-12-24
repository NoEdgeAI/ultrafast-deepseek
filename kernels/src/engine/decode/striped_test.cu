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
tick* watch[8];
bool measuring=false;

using namespace std;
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
constexpr int MAXB=32;
bf *x[8],*y[8];
unsigned* seq[8];cudaStream_t st[8];cudaGraphExec_t ex[8];cudaGraph_t graph[8];
cudaEvent_t start[8],endtime_[8];
unsigned char* shared_;
vector<bf> expected;
constexpr int slot=WIDTH/2;
constexpr int bytes=hostshm::HEADER_BYTES+WIDTH*26;
void initialize(){
    int cards=0;CUDA(cudaGetDeviceCount(&cards));
    if(cards!=nr||(nr!=2&&nr!=8))abort();
    CUDA(cudaHostAlloc(&shared_,bytes,cudaHostAllocPortable|cudaHostAllocMapped));
    memset(shared_,0,bytes);
    mt19937 rng(52922);normal_distribution<float>d(0,1);
    vector<float> sum(slot*MAXB,0);
    for(int i=0;i<nr;i++){
        CUDA(cudaSetDevice(i));
        CUDA(cudaStreamCreateWithFlags(&st[i],cudaStreamNonBlocking));
        CUDA(cudaMalloc(&x[i],WIDTH*MAXB));CUDA(cudaMalloc(&y[i],WIDTH*MAXB));
        CUDA(cudaMalloc(&watch[i],MAXB*8*sizeof(tick)));CUDA(cudaMalloc(&seq[i],512));CUDA(cudaEventCreate(&start[i]));CUDA(cudaEventCreate(&endtime_[i]));
        vector<bf> a(slot*MAXB);
        for(int j=0;j<slot*MAXB;j++){
            float val=d(rng);
            if(j%20==0)val*=float(1<<(i%6));
            if(j%20==1)val=(i%2==1?-1.f:1.f);
            if(j%20==2)val=(i%3==1?1.f/256:1.f);
            a[j]=__float2bfloat16_rn(val);
            sum[j]+=float(a[j]);
        }
        CUDA(cudaMemcpy(x[i],a.data(),WIDTH*MAXB,cudaMemcpyHostToDevice));
    }
    for(auto v:sum)expected.push_back(__float2bfloat16_rn(v));
}
void run(Plan p,int aff,vector<int> rows){
    memset(shared_,0,bytes);
    void* crew=nullptr;
    if(p.algorithm==0||p.algorithm==10||p.algorithm==20){
    auto cpu=p;
    if(cpu.algorithm==10||cpu.algorithm==20){
        cpu.tuning=cpu.threads/256-1;cpu.send=0;
    }
    crew=wave_open(shared_,cpu,aff);assert(crew);}
    for(int i=0;i<nr;i++){
        CUDA(cudaSetDevice(i));CUDA(cudaMemsetAsync(seq[i],0,512,st[i]));
        CUDA(cudaStreamSynchronize(st[i]));
        CUDA(cudaStreamBeginCapture(st[i],cudaStreamCaptureModeThreadLocal));
        for(int j=0;j<batch;j++){
            auto* a=x[i]+slot*j;auto* b=y[i]+slot*j;
            int size=10240*rows[j%rows.size()];
            if(p.algorithm<0){
                if(nr==8)CUDA(baseline<8>(a,b,shared_,seq[i],i,size,st[i]));
                else CUDA(baseline<2>(a,b,shared_,seq[i],i,size,st[i]));
            }else if(p.algorithm>=20){
                CUDA(striped(a,b,shared_,shared_,seq[i],i,size,st[i],p,measuring?watch[i]+8*j:nullptr));
            }else if(p.algorithm>=10){
                CUDA(fabric(a,b,shared_,shared_,seq[i],i,size,st[i],p,measuring?watch[i]+8*j:nullptr));
            }else CUDA(wave_run(a,b,shared_,shared_,seq[i],i,size,st[i],p));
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
    if(crew)wave_close(crew);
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
        CUDA(cudaGraphExecDestroy(ex[i]));CUDA(cudaGraphDestroy(graph[i]));
    }
    sort(times.begin(),times.end());
    printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f",p.nr,p.algorithm,p.nw,p.send,p.recv,p.threads,p.tuning,aff,
           rows.size()>1?0:rows[0],times.front(),times[times.size()/2],times.back());
    for(auto& seg:t){
        if(seg.empty())printf(",");
        else{sort(seg.begin(),seg.end());printf(",%.3f",seg[seg.size()/2]);}
    }
    printf("\n");fflush(stdout);
}
int main(int argc,char**argv){
    if(argc<3)return 1;
    nr=atoi(argv[1]);
    int scene=atoi(argv[2]);
    if(argc>3)nrep=atoi(argv[3]);
    if(argc>4)loops=atoi(argv[4]);
    if(nrep<1||nrep>100||loops<1||loops>512)return 1;
    initialize();
    puts("nr,algorithm,workers,send,recv,threads,flags,aff,rows,min_us,median_us,max_us,d2h,first_barrier,reduce,second_barrier,read,final");
    Plan base{nr,0,0,1,1024,-1,0};
    vector<int> mix{8,2,7,1,6,5,8,8,4,2,7,3,8,5,6,3};


    if(scene==0){
        measuring=true;
        for(int m:{4,6,8}){
            for(int x:{0,4,20}){
                for(int z:{21,22,23})run({nr,0,x,20,1024,z,1},0,{m});
                run({nr,32,x,20,512,20,1},nr==2?2:0,{m});
            }
        }
    }else if(scene==1){
        for(int m:{4,6,8}){
            run(base,0,{m});
            run({nr,0,1,1,1024,1,0},0,{m});
            for(int z:{21,22,23})for(int tx:{0,1,4,12,24,48})for(int rx:{4,24}){
                if(z==22&&rx==24)continue;
                for(int q:{512,1024})for(int w=1;w<=(nr==8?2:1);w++)run({nr,0,tx,rx,q,z,w},0,{m});
            }
            for(int tx:{0,4,20,48})for(int q:{256,512,768,1024})
                run({nr,32,tx,20,q,20,1},nr==2?2:0,{m});
            run(base,0,{m});
        }
    }else if(scene==2||scene==3){
        vector<int> lengths={4,5,6,7,8};
        mt19937 eng(7931*scene);
        shuffle(lengths.begin(),lengths.end(),eng);
        for(int m:lengths){
            run(base,0,{m});
            vector<Plan> variants;
            variants.push_back({nr,0,1,1,1024,m==5?1:2,0});
            for(int z:{21,22,23})for(int tx:{0,4,20,48})for(int rx:{4,24}){
                if(z==22&&rx==24)continue;
                for(int q:{512,1024})for(int w:{1,2})variants.push_back({nr,0,tx,rx,q,z,w});
            }
            shuffle(variants.begin(),variants.end(),eng);
            for(auto& p:variants)run(p,0,{m});
            run(base,0,{m});
        }
    }else if(scene==4){
        for(int j=0;j<2;j++){
            for(auto& m:mix)m=m%8+1;
            for(int z:{21,22,23})for(int tx:{0,4,20,48})for(int rx:{4,24}){
                if(z==22&&rx==24)continue;
                for(int q:{512,1024})for(int w:{1,2})run({nr,0,tx,rx,q,z,w},0,mix);
            }
        }
    }else if(scene==5){
        for(int m:{4,6,8}){
            run(base,0,{m});
            for(int tx:{0,4,20,48})for(int q:{256,512,768,1024})for(int w:{16,24,32})
                run({nr,w,tx,20,q,20,1},nr==2?2:0,{m});
            run(base,0,{m});
        }
    }else return 1;
    return 0;
}
