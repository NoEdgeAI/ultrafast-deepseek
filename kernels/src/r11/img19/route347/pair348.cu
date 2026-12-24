// Ordered BF16 reduce on two independent, alternating segments. This
// exercises both the storage protocol and the dependency on each consumer.
#include "link.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <linux/mempolicy.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#include <cuda_runtime.h>

extern "C" void* create_pipe();
extern "C" void release_pipe(void*);
extern "C" int pipeline(void*,void*,void*,void*,void*,int,int,int,int,cudaStream_t,void*,int,int);
extern "C" void* create_pipe348();
extern "C" void release_pipe348(void*);
extern "C" void* cpu_start348(void*,int,int,int,int);
extern "C" void cpu_release348(void*);
extern "C" int paired348(void*,void*,void*,void*,void*,int,int,int,int,cudaStream_t,void*,int,int,cudaStream_t);

using Clock = std::chrono::steady_clock;
constexpr int stride = 4096*10240;
constexpr int base = 1920*10240;
constexpr int tail = 2170*10240;
constexpr int length = (base + tail) / 2;

static void check(int status,int line) {
    if (status) {
        fprintf(stderr,"CUDA status %d at line %d\n", status, line);
        exit(2);
    }
}
#define CUDA(expr) check(int(expr), __LINE__)

struct Device {
    void *region, *stock, *test;
    unsigned *seq, *error;
    uint16_t *input, *out, *expected;
    cudaStream_t main, send, first;
    cudaEvent_t begin, done[2];
    cudaGraphExec_t launch;
};

static void locality(void* start, size_t span, unsigned long mask) {
    int policy = mask==3 ? MPOL_INTERLEAVE : MPOL_BIND;
    if (syscall(SYS_mbind,start,span,policy,&mask,64,0)) {
        perror("placement"); exit(3);
    }
    memset(start,0,span);
}

static void bind(int id) {
    cpu_set_t cores;
    CPU_ZERO(&cores);
    CPU_SET(id,&cores);
    if (pthread_setaffinity_np(pthread_self(),sizeof(cores),&cores)) exit(3);
}

static void make_reference(Device* g, int seed) {
    std::mt19937 rng(seed);
    std::vector<uint16_t> v(length);
    std::vector<float> sum(length,0.0f);
    for (int i=0;i<8;i++) {
        for (int j=0;j<length;j++) {
            v[j] = uint16_t((rng() & 0x807fu) | (105 + rng()%36) << 7);
            uint32_t bits = uint32_t(v[j]) << 16;
            float x;
            memcpy(&x,&bits,4);
            sum[j] += x;
        }
        CUDA(cudaSetDevice(i));
        CUDA(cudaMemcpy(g[i].input,v.data(),length*2,cudaMemcpyHostToDevice));
    }
    for (int j=0;j<length;j++) {
        uint32_t bits;
        memcpy(&bits,&sum[j],4);
        v[j]=(bits+0x7fffu+((bits>>16)&1u))>>16;
    }
    for (int i=0;i<8;i++) {
        CUDA(cudaSetDevice(i));
        CUDA(cudaMemcpy(g[i].expected,v.data(),length*2,cudaMemcpyHostToDevice));
    }
}

// Vary every round by a shared exact sign flip. Signed zeros resulting
// from cancellation are positive for both signs under round-to-nearest.
__global__ void toggle(uint16_t* x, uint16_t* y, int n) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j<n) {
        x[j]^=0x8000;
        if (y[j]&0x7fff) y[j]^=0x8000;
    }
}
__global__ void compare(const uint16_t* actual,const uint16_t* expected,int n,unsigned* bad) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j<n && actual[j]!=expected[j]) atomicAdd(bad,1);
}
__global__ void burn(unsigned us) {
    unsigned long long start,now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    do {
        __nanosleep(200);
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    } while (now-start < 1000ULL*us);
}

struct Options {int choice,workers,chunk,policy;};

static void issue(Device& d, void* host,int r,int j,Options c) {
    auto x=d.input+(j?base/2:0);
    auto y=d.out+(j?base/2:0);
    int bytes=j?tail:base;
    CUDA(cudaEventRecord(d.begin,d.main));
    CUDA(cudaStreamWaitEvent(d.send,d.begin));
    cudaStream_t result=d.send;
    if (!c.choice) {
        CUDA(pipeline(x,y,d.region,host,d.seq,r,bytes,stride,c.workers,d.send,d.stock,c.chunk,0));
    } else {
        CUDA(paired348(x,y,d.region,host,d.seq,r,bytes,stride,c.workers,d.send,d.test,c.chunk,j+1,d.first));
        if (!j) result=d.first;
    }
    CUDA(cudaEventRecord(d.done[j],result));
}

static void capture(Device& d,void* host,int r,Options c,int usec,int skew,int depth,bool verify) {
    CUDA(cudaSetDevice(r));
    CUDA(cudaStreamBeginCapture(d.main,cudaStreamCaptureModeRelaxed));
    for (int n=0;n<depth;n++) {
        for (int j=0;j<2;j++) {
            int offset=j?base/2:0;
            int k=j?tail/2:base/2;
            if (n) {
                CUDA(cudaStreamWaitEvent(d.main,d.done[j]));
                if (verify) compare<<<(k+255)/256,256,0,d.main>>>(d.out+offset,d.expected+offset,k,d.error);
            }
            if (verify) toggle<<<(k+255)/256,256,0,d.main>>>(d.input+offset,d.expected+offset,k);
            int delay = usec + (r==(n+2*j)%8 ? skew : 0);
            if (delay) burn<<<1,32,0,d.main>>>(delay);
            issue(d,host,r,j,c);
        }
    }
    for (int j=0;j<2;j++) {
        CUDA(cudaStreamWaitEvent(d.main,d.done[j]));
        if (verify) {
            int offset=j?base/2:0;
            int k=j?tail/2:base/2;
            compare<<<(k+255)/256,256,0,d.main>>>(d.out+offset,d.expected+offset,k,d.error);
        }
    }
    cudaGraph_t graph;
    CUDA(cudaStreamEndCapture(d.main,&graph));
    CUDA(cudaGraphInstantiate(&d.launch,graph,nullptr,nullptr,0));
    CUDA(cudaGraphUpload(d.launch,d.main));
    CUDA(cudaGraphDestroy(graph));
}

static void sync(Device* g) {
    for (int r=0;r<8;r++) {
        CUDA(cudaSetDevice(r));
        CUDA(cudaStreamSynchronize(g[r].main));
    }
}

static void run(Device* g,void* host,int trial,Options c,int delay,int skew,int runs,
                int depth,bool verify,int placement) {
    memset(host,0,HDR);
    memset(static_cast<char*>(host)+HDR+stride*8,0xff,stride);
    for(int r=0;r<8;r++) {
        auto& d=g[r];
        CUDA(cudaSetDevice(r));
        CUDA(cudaMemset(d.seq,0,128));
        CUDA(cudaMemset(d.error,0,128));
        capture(d,host,r,c,delay,skew,depth,verify);
    }
    sync(g);
    void* team = c.choice ? cpu_start348(host,stride,c.workers,-7,c.policy) :
                            cpu_start(host,stride,c.workers,-7,c.policy);
    if (!team) exit(4);
    for (int t=-1;t<runs;t++) {
        auto begin=Clock::now();
        for(int r=0;r<8;r++) {
            CUDA(cudaSetDevice(r));
            CUDA(cudaGraphLaunch(g[r].launch,g[r].main));
        }
        sync(g);
        auto ms=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
        if (t>=0) printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.6f\n",trial,placement,
            c.choice,c.workers,c.chunk/1024,delay,skew,depth,int(verify),t,ms/depth);
    }
    if (c.choice) cpu_release348(team);
    else cpu_release(team);
    auto expected = (runs+1)*depth*((base+c.chunk-1)/c.chunk+(tail+c.chunk-1)/c.chunk);
    if (static_cast<Flags*>(host)->error.value) exit(8);
    for (int r=0;r<8;r++) {
        unsigned count[2];
        CUDA(cudaSetDevice(r));
        CUDA(cudaMemcpy(count,g[r].seq,4,cudaMemcpyDeviceToHost));
        CUDA(cudaMemcpy(count+1,g[r].error,4,cudaMemcpyDeviceToHost));
        if (count[0]!=unsigned(expected) || count[1]) {
            fprintf(stderr,"trial %d rank %d: counters %u, %u (expected %d)\n",
                    trial,r,count[0],count[1],expected);
            exit(9);
        }
        CUDA(cudaGraphExecDestroy(g[r].launch));
    }
    fflush(stdout);
}

int main(int argc,char** argv) {
    if (argc!=4) return 1;
    int mode=atoi(argv[1]),placement=atoi(argv[2]),seed=atoi(argv[3]);
    if (mode<0 || mode>5 || placement<1 || placement>7) return 1;
    int count;
    CUDA(cudaGetDeviceCount(&count));
    if (count!=8) return 1;
    size_t size=9*stride+HDR;
    auto host = static_cast<char*>(mmap(nullptr,size,PROT_READ|PROT_WRITE,MAP_SHARED|MAP_ANONYMOUS,-1,0));
    if (host==MAP_FAILED) return 1;
    locality(host,HDR,2);
    for (int i=0;i<8;i++) locality(host+HDR+i*stride,stride,i<2?1:2);
    auto output = host+HDR+8*stride;
    if (placement<=3) {
        locality(output,stride,placement);
    } else {
        for (int section=0;section<40;section++) {
            bool node0 = placement==4 ? section%4==0 : placement==5 ? section%2==0 :
                         placement==6 ? section%8==0 : section%4!=3;
            locality(output+section*(1<<20),1<<20,node0?1:2);
        }
    }
    std::vector<void*> pages;
    for(int q=0;q<9*stride;q+=4096) pages.push_back(host+HDR+q);
    std::vector<int> nodes(pages.size(),-1);
    if (syscall(SYS_move_pages,0,pages.size(),pages.data(),nullptr,nodes.data(),0)<0) return 5;
    fprintf(stderr,"placements:");
    for(int i=0;i<9;i++)
        fprintf(stderr," %d",int(std::count(nodes.begin()+i*10240,nodes.begin()+(i+1)*10240,0)));
    fprintf(stderr,"\n");
    bind(48);
    CUDA(cudaSetDevice(0));
    CUDA(cudaHostRegister(host,size,cudaHostRegisterMapped|cudaHostRegisterPortable));
    Device g[8]{};
    for (int r=0;r<8;r++) {
        auto& d=g[r];
        CUDA(cudaSetDevice(r));
        CUDA(cudaHostGetDevicePointer(&d.region,host,0));
        CUDA(cudaMalloc(&d.input,stride));
        CUDA(cudaMalloc(&d.out,stride));
        CUDA(cudaMalloc(&d.expected,stride));
        CUDA(cudaMalloc(&d.seq,128));
        CUDA(cudaMalloc(&d.error,128));
        CUDA(cudaStreamCreateWithFlags(&d.main,cudaStreamNonBlocking));
        CUDA(cudaStreamCreateWithFlags(&d.send,cudaStreamNonBlocking));
        CUDA(cudaStreamCreateWithFlags(&d.first,cudaStreamNonBlocking));
        CUDA(cudaEventCreateWithFlags(&d.begin,cudaEventDisableTiming));
        CUDA(cudaEventCreateWithFlags(d.done,cudaEventDisableTiming));
        CUDA(cudaEventCreateWithFlags(d.done+1,cudaEventDisableTiming));
        d.stock=create_pipe();
        d.test=create_pipe348();
        if (!d.stock || !d.test) return 4;
    }
    make_reference(g,seed);
    std::vector<Options> list = {{0,24,2048*1024,1},{1,24,2048*1024,1}};
    if (mode==1) {
        for (int workers : {16,24,28,32}) for (int k : {768,1024,1536,2560,3072,4096}) {
            list.push_back({1,workers,k*1024,1});
        }
    }
    if (mode==2 || mode==4) {
        for (int k : {3072,4096,5120,6144}) list.push_back({1,24,k*1024,1});
    }
    if (mode==5) {
        list={{0,24,2048*1024,1},{1,24,4096*1024,1},{1,24,6144*1024,1}};
    }
    int trial=0;
    std::mt19937 rng(seed+3401);
    long long checked=0;
    for (auto c:list) {
        run(g,host,trial++,c,0,260,1,3,true,placement);
        checked+=int64_t(6)*length*8;
    }
    std::vector<int> costs={0,1800,2900};
    if (mode==1) costs={1400};
    if (mode==2) costs={0,1100,1900,2800,3500,4150};
    if (mode==3) costs={1200,2400};
    if (mode==4) costs={1950};
    if (mode==5) costs={500,1650,2330,3220};
    for (int cost:costs) {
        for (int skew : {0,500}) {
            std::shuffle(list.begin(),list.end(),rng);
            for (auto c:list) {
                run(g,host,trial++,c,cost,skew,mode==1?4:7,mode==1?5:7,false,placement);
            }
        }
    }
    for(int r=0;r<8;r++) {
        auto& d=g[r];
        CUDA(cudaSetDevice(r));
        release_pipe(d.stock);
        release_pipe348(d.test);
        CUDA(cudaStreamDestroy(d.first));
        CUDA(cudaStreamDestroy(d.send));
        CUDA(cudaStreamDestroy(d.main));
        CUDA(cudaEventDestroy(d.begin));
        CUDA(cudaEventDestroy(d.done[0]));
        CUDA(cudaEventDestroy(d.done[1]));
        CUDA(cudaFree(d.input));CUDA(cudaFree(d.out));CUDA(cudaFree(d.expected));
        CUDA(cudaFree(d.seq));CUDA(cudaFree(d.error));
    }
    CUDA(cudaSetDevice(0));
    CUDA(cudaHostUnregister(host));
    munmap(host,size);
    fprintf(stderr,"verified %lld BF16 entries in %d trials\n",checked,trial);
}
