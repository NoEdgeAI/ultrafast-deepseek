// One local CUDA device, one registered host page and no model context.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <sys/mman.h>

using Clock = std::chrono::steady_clock;
#define RT386(c) do { auto r=(c); if(r){fprintf(stderr,"cuda: %d at %d\n",int(r),__LINE__);return 3;} } while(0)
#define DR386(c) do { CUresult r=(c); if(r){const char* s; cuGetErrorName(r,&s); fprintf(stderr,"driver: %s at %d\n",s,__LINE__);return 4;} } while(0)

int main(){
    int n=-1;
    RT386(cudaGetDeviceCount(&n));
    if(n!=1) return 1;
    RT386(cudaSetDevice(0));
    cudaStream_t stream;
    RT386(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    CUdevice dev=0;
    DR386(cuCtxGetDevice(&dev));
    int full=0,remote=0;
    DR386(cuDeviceGetAttribute(&full,CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS,dev));
    DR386(cuDeviceGetAttribute(&remote,CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES,dev));
    printf("64 bit stream: %d, flush support: %d\n",full,remote);
    auto* host=static_cast<uint64_t*>(mmap(nullptr,4096,PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_SHARED,-1,0));
    if(host==MAP_FAILED) return 1;
    memset(host,0,4096);
    RT386(cudaHostRegister(host,4096,cudaHostRegisterMapped|cudaHostRegisterPortable));
    void* p;
    RT386(cudaHostGetDevicePointer(&p,host,0));
    auto addr=reinterpret_cast<CUdeviceptr>(p);
    DR386(cuStreamWriteValue32(stream,addr,0x170420,0));
    RT386(cudaStreamSynchronize(stream));
    if(host[0]!=0x170420)return 5;
    DR386(cuStreamWaitValue32(stream,addr,0x170420,CU_STREAM_WAIT_VALUE_EQ));
    RT386(cudaStreamSynchronize(stream));
    if(full) {
        for(uint64_t i=0;i<130;i++) {
            uint64_t value=0xf7ff0000fffffff0ull+i;
            DR386(cuStreamWriteValue64(stream,addr,value,0));
            RT386(cudaStreamSynchronize(stream));
            if(host[0]!=value)return 6;
            DR386(cuStreamWaitValue64(stream,addr,value,CU_STREAM_WAIT_VALUE_GEQ));
            RT386(cudaStreamSynchronize(stream));
        }
        uint64_t value=0xf86251d6827f0da6ull;
        RT386(cudaStreamBeginCapture(stream,cudaStreamCaptureModeRelaxed));
        DR386(cuStreamWriteValue64(stream,addr,value,0));
        DR386(cuStreamWaitValue64(stream,addr,value,CU_STREAM_WAIT_VALUE_EQ));
        cudaGraph_t graph;
        RT386(cudaStreamEndCapture(stream,&graph));
        cudaGraphExec_t exec;
        RT386(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
        for(int i=0;i<64;i++) {
            memset(host,0,8);
            RT386(cudaGraphLaunch(exec,stream));
            RT386(cudaStreamSynchronize(stream));
            if(host[0]!=value)return 8;
        }
        RT386(cudaGraphExecDestroy(exec));
        RT386(cudaGraphDestroy(graph));
    }
    RT386(cudaStreamDestroy(stream));
    RT386(cudaHostUnregister(host));
    munmap(host,4096);
    printf("checked386\n");
}
