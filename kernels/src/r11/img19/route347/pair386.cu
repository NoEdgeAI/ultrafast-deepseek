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
__global__ void signal384(Cell* p,U step){
 if(threadIdx.x==0)publish(p,step);
}
__global__ void wait384(Cell* p,U step){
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
    signal384<<<1,32,0,s>>>(&f->ready[rank],step);
    wait384<<<1,32,0,v->rx>>>(&f->ready[remote],step);
    CHECK(cudaMemcpyAsync(dst+i,h+remote*v->stride+i,num,cudaMemcpyHostToDevice,v->rx));
 }
 signal384<<<1,32,0,v->rx>>>(&f->done[rank],step);
 CHECK(cudaEventRecord(v->rec,v->rx));CHECK(cudaStreamWaitEvent(s,v->rec));
 wait384<<<1,32,0,s>>>(&f->done[remote],step);
 return int(cudaPeekAtLastError());
}

// Transport arbitrary BF16 bit strings without changing any arithmetic.
// Four threads share an exponent origin for 32 values. On range overflow
// they store the missing four bits per value in a disjoint mapped plane.
namespace span384 {
constexpr unsigned sign = 0x80008000u;
constexpr unsigned field = 0x07ff07ffu;

__device__ __forceinline__ unsigned peak(unsigned pair) {
    return max(pair&0x7fffu,(pair>>16)&0x7fffu);
}
__device__ __forceinline__ unsigned delta(unsigned pair,unsigned offset) {
    unsigned lo=pair&0x7fff,hi=(pair>>16)&0x7fff;
    return (lo ? lo-offset : 0u) | ((hi ? hi-offset : 0u)<<16);
}
__device__ __forceinline__ bool escapes(unsigned pair,unsigned offset) {
    unsigned lo=pair&0x7fff,hi=(pair>>16)&0x7fff;
    return (lo && lo<=offset) || (hi && hi<=offset);
}
__device__ __forceinline__ unsigned trailer(unsigned pair) {
    return ((pair>>11)&15u)|((pair>>23)&240u);
}

__global__ void encode(const unsigned* __restrict__ in, unsigned* __restrict__ out,
                       unsigned* __restrict__ extra, int n) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=n) return;
    unsigned a=in[i],b=in[n+i],c=in[2*n+i],d=in[3*n+i];
    auto* header=reinterpret_cast<unsigned char*>(out+3*n);
    unsigned mx=max(max(peak(a),peak(b)),max(peak(c),peak(d)));
    unsigned mask=__activemask();
    mx=max(mx,__shfl_xor_sync(mask,mx,2,4));
    mx=max(mx,__shfl_xor_sync(mask,mx,1,4));
    unsigned base=unsigned(max(0,int(mx>>7)-15));
    unsigned offset=base<<7;
    bool fail=escapes(a,offset)||escapes(b,offset)||escapes(c,offset)||escapes(d,offset);
    unsigned flags=__ballot_sync(mask,fail);
    bool raw=(flags>>(i&28))&15u;
    if((i&3)==0) header[i/4]=raw?255:base;
    if(raw) {
        extra[i]=trailer(a)|(trailer(b)<<8)|(trailer(c)<<16)|(trailer(d)<<24);
        offset=0;
    }
    unsigned p=(a&sign)|(delta(a,offset)&field);
    unsigned q=(b&sign)|(delta(b,offset)&field);
    unsigned r=(c&sign)|(delta(c,offset)&field);
    unsigned s=((d&sign)>>4)|(delta(d,offset)&field);
    out[i]=p|((s<<11)&0x78007800u);
    out[n+i]=q|((s<<7)&0x78007800u);
    out[2*n+i]=r|((s<<3)&0x78007800u);
}

__device__ __forceinline__ unsigned restore(unsigned q,unsigned offset) {
    unsigned lo=q&2047u, hi=(q>>16)&2047u;
    return (q&sign)|(lo ? lo+offset : 0u)|((hi ? hi+offset : 0u)<<16);
}
__device__ __forceinline__ unsigned raw(unsigned q,unsigned tail) {
    return (q&(sign|field))|((tail&15u)<<11)|((tail&240u)<<23);
}

__global__ void decode(const unsigned* __restrict__ src,const unsigned* __restrict__ extension,
                       unsigned* __restrict__ output,int n) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    unsigned p=src[i],q=src[i+n],r=src[i+2*n];
    unsigned s=((p>>11)&0x000f000fu)|((q>>7)&0x00f000f0u)|
               ((r>>3)&0x07000700u)|((r<<1)&sign);
    unsigned code=reinterpret_cast<const unsigned char*>(src+3*n)[i/4];
    if(code==255) {
        unsigned tail=extension[i];
        p=raw(p,tail);
        q=raw(q,tail>>8);
        r=raw(r,tail>>16);
        s=raw(s,tail>>24);
    } else {
        unsigned offset=code<<7;
        p=restore(p,offset);
        q=restore(q,offset);
        r=restore(r,offset);
        s=restore(s,offset);
    }
    output[i]=p;
    output[n+i]=q;
    output[2*n+i]=r;
    output[3*n+i]=s;
}
}

// The extra plane lies after all the transmitted chunks, within the same
// pinned slot. The stream publishes a ready value only after the producing
// kernel and its D2H copy finish. The last H2D and decode both precede ACK.
extern "C" int exchange384(Context* v,const char* x,char* output,void* send,void* receive,
                           int bytes,int chunk,cudaStream_t stream) {
    if(!v||!x||!output||!send||!receive||chunk<65536||chunk%1024||
        (bytes!=2048*10240 && bytes!=2042*10240)||bytes*5/4>v->stride) return -1;
    int here=v->rank,there=here^1;
    U step=(++v->seq)*4096;
    auto* own=v->h+4096+here*v->stride;
    auto* remote=v->h+4096+there*v->stride;
    auto* mapped=reinterpret_cast<char*>(v->d)+4096;
    auto* tail=mapped+here*v->stride+bytes;
    auto* side=mapped+there*v->stride+bytes;
    CHECK(cudaEventRecord(v->tx,stream));
    CHECK(cudaStreamWaitEvent(v->rx,v->tx));
    for(int i=0;i<bytes;i+=chunk) {
        ++step;
        int num=min(chunk,bytes-i);
        int count=num/16;
        int encoded=num*3/4+count/4;
        auto* packed=reinterpret_cast<unsigned*>(static_cast<char*>(send)+i);
        auto* peer=reinterpret_cast<unsigned*>(static_cast<char*>(receive)+i);
        span384::encode<<<(count+255)/256,256,0,stream>>>(
            reinterpret_cast<const unsigned*>(x+i),packed,reinterpret_cast<unsigned*>(tail+i/4),count);
        CHECK(cudaPeekAtLastError());
        CHECK(cudaMemcpyAsync(own+i,packed,encoded,cudaMemcpyDeviceToHost,stream));
        signal384<<<1,32,0,stream>>>(&v->d->ready[here],step);
        wait384<<<1,32,0,v->rx>>>(&v->d->ready[there],step);
        CHECK(cudaMemcpyAsync(peer,remote+i,encoded,cudaMemcpyHostToDevice,v->rx));
        span384::decode<<<(count+255)/256,256,0,v->rx>>>(
            peer,reinterpret_cast<const unsigned*>(side+i/4),reinterpret_cast<unsigned*>(output+i),count);
        CHECK(cudaPeekAtLastError());
    }
    signal384<<<1,32,0,v->rx>>>(&v->d->done[here],step);
    CHECK(cudaEventRecord(v->rec,v->rx));
    CHECK(cudaStreamWaitEvent(stream,v->rec));
    wait384<<<1,32,0,stream>>>(&v->d->done[there],step);
    return int(cudaPeekAtLastError());
}

// GPU copy-engine operations on the existing registered page. Each signal
// follows this generation's local D2H copy. Both devices post their local
// signal before the paired wait, even with a single active CUDA engine.
#include <cuda.h>

static inline int signal386(Cell* cell,U n,cudaStream_t s) {
    return int(cuStreamWriteValue64(s,reinterpret_cast<CUdeviceptr>(cell),n,0));
}

static inline int wait386(Cell* cell,U n,cudaStream_t s) {
    return int(cuStreamWaitValue64(s,reinterpret_cast<CUdeviceptr>(cell),n,CU_STREAM_WAIT_VALUE_GEQ));
}

extern "C" int stream386(Context* v,const char* x,char* output,void* send,void* receive,
                         int bytes,int chunk,int mode,cudaStream_t stream) {
    if(!v||!x||!output||!send||!receive||chunk<65536||chunk%1024||mode<1||mode>4||
        (bytes!=2048*10240 && bytes!=2042*10240)||bytes*5/4>v->stride) return -1;
    int here=v->rank,there=here^1;
    U step=(++v->seq)*4096;
    auto* own=v->h+4096+here*v->stride;
    auto* remote=v->h+4096+there*v->stride;
    auto* mapped=reinterpret_cast<char*>(v->d)+4096;
    auto* tail=mapped+here*v->stride+bytes;
    auto* side=mapped+there*v->stride+bytes;
    auto* tx=static_cast<char*>(send);
    auto* rx=static_cast<char*>(receive);
    int count=bytes/16;
    bool packed=mode>=3;
    bool hardware=mode==1 || mode==3;
    if(packed) {
        span384::encode<<<(count+255)/256,256,0,stream>>>(reinterpret_cast<const unsigned*>(x),
            reinterpret_cast<unsigned*>(tx),reinterpret_cast<unsigned*>(tail),count);
        CHECK(cudaPeekAtLastError());
    }
    int limit=packed?bytes*3/4+count/4:bytes;
    const char* src=packed?tx:x;
    char* dst=packed?rx:output;
    for(int i=0;i<limit;i+=chunk) {
        ++step;
        int num=min(chunk,limit-i);
        CHECK(cudaMemcpyAsync(own+i,src+i,num,cudaMemcpyDeviceToHost,stream));
        if(hardware) {
            CHECK(signal386(&v->d->ready[here],step,stream));
        } else {
            signal384<<<1,32,0,stream>>>(&v->d->ready[here],step);
        }
        CHECK(cudaEventRecord(v->tx,stream));
        CHECK(cudaStreamWaitEvent(v->rx,v->tx));
        if(hardware) {
            CHECK(wait386(&v->d->ready[there],step,v->rx));
        } else {
            wait384<<<1,32,0,v->rx>>>(&v->d->ready[there],step);
        }
        CHECK(cudaMemcpyAsync(dst+i,remote+i,num,cudaMemcpyHostToDevice,v->rx));
    }
    if(packed) {
        span384::decode<<<(count+255)/256,256,0,v->rx>>>(reinterpret_cast<unsigned*>(rx),
            reinterpret_cast<const unsigned*>(side),reinterpret_cast<unsigned*>(output),count);
        CHECK(cudaPeekAtLastError());
    }
    if(hardware) {
        CHECK(signal386(&v->d->done[here],step,v->rx));
    } else {
        signal384<<<1,32,0,v->rx>>>(&v->d->done[here],step);
    }
    CHECK(cudaEventRecord(v->rec,v->rx));
    CHECK(cudaStreamWaitEvent(stream,v->rec));
    if(hardware) {
        CHECK(wait386(&v->d->done[there],step,stream));
    } else {
        wait384<<<1,32,0,stream>>>(&v->d->done[there],step);
    }
    return int(cudaPeekAtLastError());
}
