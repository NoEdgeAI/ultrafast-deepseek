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
