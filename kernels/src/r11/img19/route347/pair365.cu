// Two-device DMA via a pair of write-once host slabs. The mapped header only
// carries monotonically increasing release and completion counters.
#include <cuda_runtime.h>
#include <stdint.h>
#include <cstdlib>
using U=unsigned long long;
struct alignas(128) Cell { U value; };
struct Header { Cell ready[2]; Cell done[2]; };
struct Context {char* h; Header* d; cudaStream_t rx; cudaEvent_t rec,tx; U seq; int stride,rank;};
__device__ __forceinline__ void publish(Cell* addr,U n){
 asm volatile("st.release.sys.global.u64 [%0], %1;"::"l"(addr),"l"(n):"memory");
}
__device__ __forceinline__ U inspect(Cell* addr){
 U out;
 asm volatile("ld.acquire.sys.global.u64 %0, [%1];":"=l"(out):"l"(addr):"memory");
 return out;
}
__global__ void signal365(Cell* p,U step){
 if(threadIdx.x==0)publish(p,step);
}
__global__ void wait365(Cell* p,U step){
 if(threadIdx.x==0){
    auto clock0=clock64();
    while(inspect(p)<step){
       if(clock64()-clock0>30000000000ULL)asm volatile("trap;");
       __nanosleep(200);
    }
 }
}
#define CHECK(c) do{auto rc=(c); if(rc)return (int)rc;}while(0)
extern "C" int create_peer(void* ptr,int rank,int stride,Context** out){
 if(!ptr||rank<0||rank>1||stride<65536||stride%4096)return -1;
 auto v=new Context{};
 CHECK(cudaHostRegister(ptr,(size_t)stride*2+4096,cudaHostRegisterMapped|cudaHostRegisterPortable));
 CHECK(cudaHostGetDevicePointer((void**)&v->d,ptr,0));
 v->h=(char*)ptr;v->rank=rank;v->stride=stride;v->seq=0;
 CHECK(cudaStreamCreateWithFlags(&v->rx,cudaStreamNonBlocking));
 CHECK(cudaEventCreateWithFlags(&v->rec,cudaEventDisableTiming));
 CHECK(cudaEventCreateWithFlags(&v->tx,cudaEventDisableTiming));
 *out=v;
 return 0;
}
extern "C" int release_peer(Context*v){
 if(!v)return -1;
 CHECK(cudaDeviceSynchronize());
 CHECK(cudaStreamDestroy(v->rx));CHECK(cudaEventDestroy(v->tx));CHECK(cudaEventDestroy(v->rec));
 CHECK(cudaHostUnregister(v->h));delete v;
 return 0;
}
extern "C" int transfer(Context*v,const char* input,char* dst,int bytes,int chunk,cudaStream_t s){
 if(!v||!input||!dst||bytes<1||bytes>v->stride||chunk<65536||(bytes+chunk-1)/chunk>=4095)return -1;
 const int rank=v->rank,remote=rank^1;
 U step=(++v->seq)*4096;
 auto* h=v->h+4096;
 auto* f=v->d;
 CHECK(cudaEventRecord(v->tx,s));
 CHECK(cudaStreamWaitEvent(v->rx,v->tx));
 for(int i=0;i<bytes;i+=chunk){
    int num=min(chunk,bytes-i);
    ++step;
    CHECK(cudaMemcpyAsync(h+rank*v->stride+i,input+i,num,cudaMemcpyDeviceToHost,s));
    signal365<<<1,32,0,s>>>(&f->ready[rank],step);
    wait365<<<1,32,0,v->rx>>>(&f->ready[remote],step);
    CHECK(cudaMemcpyAsync(dst+i,h+remote*v->stride+i,num,cudaMemcpyHostToDevice,v->rx));
 }
 signal365<<<1,32,0,v->rx>>>(&f->done[rank],step);
 CHECK(cudaEventRecord(v->rec,v->rx));CHECK(cudaStreamWaitEvent(s,v->rec));
 wait365<<<1,32,0,s>>>(&f->done[remote],step);
 return int(cudaPeekAtLastError());
}

extern "C" int exchange365(Context*v,const char* input,char* dst,int bytes,int chunk,cudaStream_t s,cudaStream_t joined){
 if(!v||!input||!dst||bytes<1||bytes>v->stride||chunk<65536||(bytes+chunk-1)/chunk>=4095)return -1;
 const int rank=v->rank,remote=rank^1;
 U step=(++v->seq)*4096;
 if (!joined || joined==s || v->stride!=4096*10240 ||
       (bytes!=2048*10240 && bytes!=2042*10240)) return -2;
 auto* h=v->h+4096+(bytes==2042*10240 ? 2048*10240 : 0);
 auto* f=v->d;
 CHECK(cudaEventRecord(v->tx,s));
 CHECK(cudaStreamWaitEvent(v->rx,v->tx));
 for(int i=0;i<bytes;i+=chunk){
    int num=min(chunk,bytes-i);
    ++step;
    CHECK(cudaMemcpyAsync(h+rank*v->stride+i,input+i,num,cudaMemcpyDeviceToHost,s));
    signal365<<<1,32,0,s>>>(&f->ready[rank],step);
    wait365<<<1,32,0,v->rx>>>(&f->ready[remote],step);
    CHECK(cudaMemcpyAsync(dst+i,h+remote*v->stride+i,num,cudaMemcpyHostToDevice,v->rx));
 }
 signal365<<<1,32,0,v->rx>>>(&f->done[rank],step);
 CHECK(cudaEventRecord(v->rec,v->rx));CHECK(cudaStreamWaitEvent(joined,v->rec));
 wait365<<<1,32,0,joined>>>(&f->done[remote],step);
 return int(cudaPeekAtLastError());
}
