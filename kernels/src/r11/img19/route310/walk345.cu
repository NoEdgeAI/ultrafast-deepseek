// Linked directly to the R335 implementation. Isolated synthetic inputs,
// no inference or model process calls. Same projection math and ID order.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <vector>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cassert>
#include <algorithm>
#include <random>
#include <climits>
#include <cstring>
#include <math_constants.h>
#include "resident335.cu"
using namespace persistent335;
#define CHK(x) do{int v_=(x);if(v_){fprintf(stderr,"CUDA %d at %d\n",v_,__LINE__);exit(4);}}while(0)
template<class T>T* blank(size_t num){
    T* p=nullptr;CHK(cudaMalloc(&p,sizeof(T)*num));CHK(cudaMemset(p,0,sizeof(T)*num));return p;
}
__global__ void fixture(Input a,int seed,int variation){
    int x=threadIdx.x+blockIdx.x*blockDim.x;
    int r=x%COL;int ix=a.rank*COL+r;
    unsigned y=unsigned(ix+x*2017u+13u)*unsigned(4093+seed*5u);
    y=(y^(y>>16))*10773u;
    float f=float(int(y%8193)-4096)*.00048828125f;
    float n=float(int((y>>16)%4117)-2058)*.0026f;
    if(variation==1){f=4096.f;n=0;}
    if(variation==2){f=x/COL==2?-CUDART_INF_F:f;n=0;}
    if(variation==3){f=(ix==129279||ix==129270)?1.e9f:f;n=0;}
    if(variation==4){f=ix%17?float(ix%119)/64:-CUDART_INF_F;n=0;}
    if(variation==5){f=-CUDART_INF_F;n=0;}
    if(variation==6){f=ix==0?1.e8f:-1.e8f;}
    const_cast<bf*>(a.base)[x]=__float2bfloat16_rn(f);
    const_cast<float*>(a.noise)[x]=n;
    if(!x)*const_cast<int*>(a.anchor)=(unsigned(seed)*9151u)%V;
}
__global__ void reference_score(Input a,int i){
    int x=threadIdx.x+blockIdx.x*blockDim.x;
    int row=x/8,lane=x&7;
    int id=a.rank*COL+row;
    if(id>=V){if(!lane)a.cache[i*COL+row]=__float2bfloat16(-CUDART_INF_F);return;}
    int pred=i?a.draws[i-1]:*a.anchor;
    const uint4* wt=(const uint4*)(a.matrix+row*256+lane*32);
    const uint4* emb=(const uint4*)(a.table+pred*256+lane*32);
    uint4 u[4],v[4];
    #pragma unroll
    for(int j=0;j<4;j++){u[j]=wt[j];v[j]=emb[j];}
    float acc=0;
    #pragma unroll
    for(int j=0;j<32;j++){
        acc=__fmaf_rn(__bfloat162float(((bf*)u)[j]),__bfloat162float(((bf*)v)[j]),acc);
    }
    #pragma unroll
    for(int j=4;j;j>>=1)acc=__fadd_rn(acc,__shfl_xor_sync(~0u,acc,j,8));
    if(!lane)a.cache[i*COL+row]=__float2bfloat16_rn(__fadd_rn(acc,__bfloat162float(a.base[i*COL+row])));
}
__global__ void reference_select(Input a,int i){
    __shared__ Winner lanes[4];
    int x=threadIdx.x;
    Winner best={-CUDART_INF_F,INT_MAX};
    #pragma unroll
    for(int j=0;j<4;j++){
        int col=blockIdx.x*512+128*j+x;
        int id=a.rank*COL+col;
        float z=__fadd_rn(__bfloat162float(a.cache[i*COL+col]),a.noise[i*COL+col]);
        best=earlier(best,Winner{z,id});
    }
    best=reduce(best,1);
    if(!(x&31))lanes[x>>5]=best;
    __syncthreads();
    if(!x){
        best=earlier(lanes[0],lanes[1]);
        best=earlier(best,lanes[2]);
        a.best[blockIdx.x]=earlier(best,lanes[3]);
    }
}
__global__ void reference_rank(Input a,int i){
    int t=threadIdx.x;
    Winner v=a.best[t];
    // Independent local reduction, preserving the earlier block on ties.
    for(int j=16;j;j>>=1){
        float z=__shfl_xor_sync(~0u,v.score,j);
        int id=__shfl_xor_sync(~0u,v.id,j);
        v=earlier(v,Winner{z,id});
    }
    Winner z=share335(a,v,i);
    if(!t){
        a.best[128+i]=z;
        a.draws[i]=z.score>-CUDART_INF_F?z.id:0;
    }
}
__global__ void clear_tail(Input a,int k){
    int t=threadIdx.x+blockIdx.x*blockDim.x;
    for(int j=t+k*COL;j<7*COL;j+=blockDim.x*gridDim.x)a.cache[j]=__float2bfloat16_rn(-CUDART_INF_F);
    if(t>=k&&t<7)a.draws[t]=0;
}
__global__ void verify(Input a,Input b,int k,int* err){
    int t=threadIdx.x+blockIdx.x*blockDim.x;
    if(t<7*COL&&((uint16_t*)a.cache)[t]!=((uint16_t*)b.cache)[t])atomicAdd(err+1,1);
    if(t<7&&(a.draws[t]!=b.draws[t]||a.draws[t]>=V||a.draws[t]<0))atomicAdd(err+2,1);
    if(t<k&&(a.best[128+t].id!=b.best[128+t].id||
        __float_as_uint(a.best[128+t].score)!=__float_as_uint(b.best[128+t].score)))atomicAdd(err+3,1);
}
struct Device{
    cudaStream_t stream;
    cudaEvent_t start,end;
    Input ref,exp;
    cudaGraphExec_t graph[3];
    void enqueue(int mode,int k){
        if(!mode){
            if(k<7)clear_tail<<<128,128,0,stream>>>(ref,k);
            for(int i=0;i<k;i++){
                reference_score<<<COL*8/128,128,0,stream>>>(ref,i);
                reference_select<<<32,128,0,stream>>>(ref,i);
                reference_rank<<<1,32,0,stream>>>(ref,i);
            }
        }else if(mode==1){CHK(launch<0>(exp,stream,false));}
        else{CHK(launch<1>(exp,stream,false));}
        CHK(cudaPeekAtLastError());
    }
};
static constexpr unsigned S=0xfffffff3u;
template<typename Fn>void all(Fn fn){
    for(int r=0;r<8;r++){CHK(cudaSetDevice(r));fn(r);}
}
int main(int argc,char**argv){
    assert(argc==4);
    int probes=atoi(argv[1]),repeat=atoi(argv[2]),width=atoi(argv[3]);
    assert(probes>=1&&probes<=96&&repeat>=0&&repeat<=65&&width>=0&&width<=24);
    assert(!getenv("CUDA_LAUNCH_BLOCKING"));
    int count=0;CHK(cudaGetDeviceCount(&count));assert(count==8);
    const int matrixWords=V*256;
    std::vector<unsigned short> em(matrixWords),wt(matrixWords);
    assert(fread(em.data(),2,matrixWords,stdin)==size_t(matrixWords));
    assert(fread(wt.data(),2,matrixWords,stdin)==size_t(matrixWords));
    std::vector<Device> g(8);
    void* host=nullptr;
    CHK(cudaHostAlloc(&host,4<<10,cudaHostAllocPortable|cudaHostAllocMapped));
    memset(host,0,4<<10);
    all([&](int r){
        size_t free,total;CHK(cudaMemGetInfo(&free,&total));assert(free>(360ull<<20));
        cudaDeviceProp prop={};CHK(cudaGetDeviceProperties(&prop,r));
        assert(prop.major==8&&prop.minor==9&&prop.multiProcessorCount>=128);
        auto& z=g[r];auto& a=z.ref;
        void* dev=nullptr;CHK(cudaHostGetDevicePointer(&dev,host,0));assert(dev&&uintptr_t(dev)%128==0);
        CHK(cudaStreamCreateWithFlags(&z.stream,cudaStreamNonBlocking));
        CHK(cudaEventCreate(&z.start));CHK(cudaEventCreate(&z.end));
        bf* table=blank<bf>(matrixWords);
        bf* w=blank<bf>(COL*256);
        CHK(cudaMemcpy(table,em.data(),2*matrixWords,cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(w,wt.data()+r*COL*256,2*256*std::min(COL,V-r*COL),cudaMemcpyHostToDevice));
        a={w,table,blank<bf>(7*COL),blank<float>(7*COL),(U*)dev,blank<unsigned>(1),
           blank<int>(4),blank<int>(1),blank<int>(1),r,blank<bf>(7*COL),blank<int64_t>(7),blank<Winner>(135)};
        CHK(cudaMemcpy(a.seq,&S,4,cudaMemcpyHostToDevice));
        z.exp=a;z.exp.cache=blank<bf>(7*COL);z.exp.draws=blank<int64_t>(7);z.exp.best=blank<Winner>(135);
        CHK(launch<0>(z.exp,z.stream,true));CHK(launch<1>(z.exp,z.stream,true));
        CHK(cudaStreamSynchronize(z.stream));
    });
    std::mt19937 rng(54661+probes+37*repeat);unsigned expected=S;
    long long matches=0;
    auto verify_all=[&](int k,bool proof){
        std::array<int64_t,7> tokens={};
        all([&](int r){
            auto& z=g[r];
            auto& a=z.ref;
            int flags[4]={};
            CHK(cudaStreamSynchronize(z.stream));
            CHK(cudaMemcpy(flags,a.error,sizeof(flags),cudaMemcpyDeviceToHost));
            for(int j=0;j<4;j++)if(flags[j]){fprintf(stderr,"mismatch rank=%d slot=%d errors=%d\n",r,j,flags[j]);exit(7);}
            unsigned n;
            CHK(cudaMemcpy(&n,a.seq,4,cudaMemcpyDeviceToHost));
            assert(n==expected);
            if(proof){
                std::array<int64_t,7> row={};
                CHK(cudaMemcpy(row.data(),z.exp.draws,7*8,cudaMemcpyDeviceToHost));
                if(!r)tokens=row;
                assert(tokens==row);
                matches+=7*COL;
            }
        });
    };
    int order[3]={0,1,2};
    for(int k=3;k<=7;k++){
        all([&](int r){
            auto& z=g[r];
            CHK(cudaMemcpy((void*)z.ref.limit,&k,4,cudaMemcpyHostToDevice));
            for(int mode=0;mode<3;mode++){
                cudaGraph_t graph=nullptr;
                CHK(cudaStreamBeginCapture(z.stream,cudaStreamCaptureModeThreadLocal));
                z.enqueue(mode,k);
                CHK(cudaStreamEndCapture(z.stream,&graph));
                CHK(cudaGraphInstantiate(&z.graph[mode],graph,nullptr,nullptr,0));
                CHK(cudaGraphUpload(z.graph[mode],z.stream));
                CHK(cudaGraphDestroy(graph));
            }
            CHK(cudaStreamSynchronize(z.stream));
        });
        auto launch_all=[&](int mode){
            all([&](int r){CHK(cudaGraphLaunch(g[r].graph[mode],g[r].stream));});
            expected+=k;
        };
        for(int j=0;j<probes;j++){
            int seed=(rng()%60000)+j;
            all([&](int r){
                auto& z=g[r];
                fixture<<<7*COL/128,128,0,z.stream>>>(z.ref,seed,(j%10<7?j%10:0));
            });
            launch_all(0);
            for(int mode:{1,2}){
                launch_all(mode);
                all([&](int r){
                    auto& z=g[r];verify<<<7*COL/128,128,0,z.stream>>>(z.ref,z.exp,k,z.ref.error);
                });
                verify_all(k,true);
            }
        }
        printf("proof %d %d %lld %u\n",k,probes,matches,expected);fflush(stdout);
        if(repeat){
            all([&](int r){auto& z=g[r];fixture<<<7*COL/128,128,0,z.stream>>>(z.ref,21381+19*repeat,0);});
            for(int j=-4;j<repeat;j++){
                std::shuffle(order,order+3,rng);
                for(int mode:order){
                    assert(width>0);
                    // Record after the first synchronized iteration. Subsequent launches
                    // are already queued on all ranks before timing starts.
                    all([&](int r){
                        auto& z=g[r];
                        CHK(cudaGraphLaunch(z.graph[mode],z.stream));
                        CHK(cudaEventRecord(z.start,z.stream));
                        for(int i=0;i<width;i++)CHK(cudaGraphLaunch(z.graph[mode],z.stream));
                        CHK(cudaEventRecord(z.end,z.stream));
                    });
                    expected+=k*(width+1);
                    verify_all(k,false);
                    float longest=0,shortest=1.e10f;
                    all([&](int r){
                        float ms=0;
                        CHK(cudaEventElapsedTime(&ms,g[r].start,g[r].end));
                        longest=std::max(longest,ms*1000.f/width);
                        shortest=std::min(shortest,ms*1000.f/width);
                    });
                    if(j>=0)printf("time %d %d %d %.5f %.5f\n",k,j,mode,longest,shortest);
                }
            }
            fflush(stdout);
        }
        all([&](int r){for(auto v:g[r].graph)CHK(cudaGraphExecDestroy(v));});
    }
    all([&](int r){
        auto& z=g[r];auto& a=z.ref;auto& b=z.exp;
        CHK(cudaStreamSynchronize(z.stream));CHK(cudaStreamDestroy(z.stream));
        for(auto p:{(void*)a.table,(void*)a.matrix,(void*)a.base,(void*)a.noise,(void*)a.seq,(void*)a.error,
            (void*)a.anchor,(void*)a.limit,(void*)a.cache,(void*)a.draws,(void*)a.best,
            (void*)b.cache,(void*)b.draws,(void*)b.best})CHK(cudaFree(p));
        CHK(cudaEventDestroy(z.start));CHK(cudaEventDestroy(z.end));
    });
    CHK(cudaFreeHost(host));
    printf("final %lld %u\n",matches,expected);
}

