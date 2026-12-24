#include <cuda.h>

// A single in-flight descriptor per generation. GPU D2H, CPU reduction
// and GPU H2D proceed in order on three independent streams.
extern "C" int exchange392(void* in,void* out,void* dev,void* host,int rank,int bytes,int stride,
                     cudaStream_t s,void* ctx,int chunk,int part,cudaStream_t complete) {
    if (!in||!out||!dev||!host||!ctx||rank<0||rank>=8||stride!=4096*10240||
        bytes<=0||bytes%128||bytes>stride||chunk<65536||chunk%128||part<0||part>2)return -1;
    int skip=(part==2?1920*10240:0);
    if (part && (!complete||complete==s||bytes!=(part==2?2170:1920)*10240))return -2;
    auto* v=static_cast<Pipe*>(ctx);
    auto* addr=static_cast<char*>(host)+HDR+skip;
    CUdeviceptr field=reinterpret_cast<CUdeviceptr>(&static_cast<Flags*>(dev)->ready[rank].value);
    for(int i=0;i<bytes;i+=chunk) {
        int size=min(chunk,bytes-i);
        TRY_LNK(cudaMemcpyAsync(addr+rank*stride+i,static_cast<char*>(in)+i,size,cudaMemcpyDeviceToHost,s));
        TRY_LNK(cudaEventRecord(v->copied,s));
        TRY_LNK(cudaStreamWaitEvent(v->reduce,v->copied,0));
        uint64_t command=(uint64_t(i+skip)<<32)|unsigned(size);
        TRY_LNK(cuStreamWriteValue64(v->reduce,field,command,0));
        TRY_LNK(cuStreamWaitValue64(v->reduce,field,0,CU_STREAM_WAIT_VALUE_EQ));
        TRY_LNK(cudaEventRecord(v->ready,v->reduce));
        TRY_LNK(cudaStreamWaitEvent(v->recv,v->ready,0));
        TRY_LNK(cudaMemcpyAsync(static_cast<char*>(out)+i,addr+8*stride+i,size,cudaMemcpyHostToDevice,v->recv));
    }
    TRY_LNK(cudaEventRecord(v->finish,v->recv));
    TRY_LNK(cudaStreamWaitEvent(part ? complete : s,v->finish,0));
    return 0;
}
