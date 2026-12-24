#include <cuda.h>
extern "C" void* begin390(Region*,int,int,int,int,int);
extern "C" int finish390(void*);

struct Channels390 {
    cudaStream_t receive,preload;
    cudaEvent_t begin,posted,received,warmed;
};

static void open390(Channels390& c) {
    CK22(cudaStreamCreateWithFlags(&c.receive,cudaStreamNonBlocking));
    CK22(cudaStreamCreateWithFlags(&c.preload,cudaStreamNonBlocking));
    for (auto e:{&c.begin,&c.posted,&c.received,&c.warmed})
        CK22(cudaEventCreateWithFlags(e,cudaEventDisableTiming));
}

static void close390(Channels390& c) {
    CK22(cudaStreamDestroy(c.receive));
    CK22(cudaStreamDestroy(c.preload));
    for(auto e:{c.begin,c.posted,c.received,c.warmed})CK22(cudaEventDestroy(e));
}

__global__ void warm390(WarmList pack,ReadBook18 recipe) {
    history_read(pack,blockIdx.x,gridDim.x,recipe);
}

static void submit390(Channels390& c,Region* host,Region* mapping,int rank,
                      void* raw,void* y,int bytes,int bands,int blocks,
                      WarmList table,ReadBook18 recipe,cudaStream_t stream) {
    CK22(cudaEventRecord(c.begin,stream));
    CK22(cudaStreamWaitEvent(c.preload,c.begin));
    warm390<<<blocks,256,0,c.preload>>>(table,recipe);
    CK22(cudaEventRecord(c.warmed,c.preload));
    int parts=bytes/64;
    for(int j=0;j<bands;j++) {
        int start=(j*parts/bands)*64;
        int amount=((j+1)*parts/bands)*64-start;
        auto control=reinterpret_cast<CUdeviceptr>(&mapping->enter[j][rank].v);
        CK22(cudaMemcpyAsync(host->inputs[rank]+start,static_cast<unsigned char*>(raw)+start,
                             amount,cudaMemcpyDeviceToHost,stream));
        CK22(cuStreamWriteValue64(stream,control,bytes,0));
        CK22(cudaEventRecord(c.posted,stream));
        CK22(cudaStreamWaitEvent(c.receive,c.posted));
        CK22(cuStreamWaitValue64(c.receive,control,0,CU_STREAM_WAIT_VALUE_EQ));
        CK22(cudaMemcpyAsync(static_cast<unsigned char*>(y)+start,host->output+start,
                             amount,cudaMemcpyHostToDevice,c.receive));
    }
    CK22(cudaEventRecord(c.received,c.receive));
    CK22(cudaStreamWaitEvent(stream,c.received));
    CK22(cudaStreamWaitEvent(stream,c.warmed));
}
