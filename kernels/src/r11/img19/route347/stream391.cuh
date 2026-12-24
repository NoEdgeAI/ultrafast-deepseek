#include <cuda.h>

extern "C" int healthy391(Context* v) {
    return v && v->guard && !v->guard->failed();
}

extern "C" int raw391(Context* v,const char* input,char* output,int bytes,int chunk,cudaStream_t stream) {
    if (!healthy391(v) || !input || !output || (bytes!=2048*10240 && bytes!=2042*10240) ||
        v->stride!=4096*10240 || chunk!=(2<<20) || !stream || v->seq>=(1ULL<<48)) return -1;
    int here=v->rank,there=here^1;
    U signal=(++v->seq)*4096;
    auto* own=v->h+4096+here*v->stride;
    auto* remote=v->h+4096+there*v->stride;
    auto addr=[](Cell* cell){return reinterpret_cast<CUdeviceptr>(cell);};
    for(int i=0;i<bytes;i+=chunk) {
        ++signal;
        int length=min(chunk,bytes-i);
        CHECK(cudaMemcpyAsync(own+i,input+i,length,cudaMemcpyDeviceToHost,stream));
        CHECK(cuStreamWriteValue64(stream,addr(&v->d->ready[here]),signal,0));
        CHECK(cudaEventRecord(v->tx,stream));
        CHECK(cudaStreamWaitEvent(v->rx,v->tx));
        CHECK(cuStreamWaitValue64(v->rx,addr(&v->d->ready[there]),signal,CU_STREAM_WAIT_VALUE_GEQ));
        CHECK(cudaMemcpyAsync(output+i,remote+i,length,cudaMemcpyHostToDevice,v->rx));
    }
    CHECK(cuStreamWriteValue64(v->rx,addr(&v->d->done[here]),signal,0));
    CHECK(cudaEventRecord(v->rec,v->rx));
    CHECK(cudaStreamWaitEvent(stream,v->rec));
    CHECK(cuStreamWaitValue64(stream,addr(&v->d->done[there]),signal,CU_STREAM_WAIT_VALUE_GEQ));
    return int(cudaPeekAtLastError());
}
