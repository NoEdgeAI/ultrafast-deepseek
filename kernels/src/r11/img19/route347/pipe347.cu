#include "pipe347.h"
#include <algorithm>

namespace {
struct Streams {
    cudaStream_t back;
    cudaEvent_t start;
    cudaEvent_t stop;
};

__device__ __forceinline__ void store_cursor(Cursor347* cursor, unsigned long long value) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(cursor), "l"(value) : "memory");
}

__device__ __forceinline__ unsigned long long read_cursor(const Cursor347* cursor) {
    unsigned long long value;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(value) : "l"(cursor) : "memory");
    return value;
}

__global__ void begin_sum(Progress347* shared, unsigned* seq, int rank, int bytes) {
    unsigned g = *seq + 1;
    if (!g) {
        store_cursor(&shared->fault, 4);
        return;
    }
    *seq = g;
    store_cursor(shared->size + rank, (static_cast<unsigned long long>(g) << 32) | bytes);
}

__global__ void post_slice(Progress347* shared, unsigned* seq, int rank, int end) {
    auto id = static_cast<unsigned long long>(*seq) << 32;
    store_cursor(shared->sent + rank, id | end);
}

__global__ void consume_slice(Progress347* shared, unsigned* seq, int workers, int end) {
    int i = threadIdx.x;
    if (i >= workers) return;
    auto goal = (static_cast<unsigned long long>(*seq) << 32) | end;
    auto began = clock64();
    unsigned iter = 0;
    while (read_cursor(shared->reduced + i) < goal) {
        if ((++iter & 63u) == 0 &&
            (clock64() - began > 14000000000ULL || read_cursor(&shared->fault))) {
            store_cursor(&shared->fault, 5);
            asm volatile("trap;");
        }
        __nanosleep(128);
    }
}
}

extern "C" void close347(void* arg) {
    auto s = static_cast<Streams*>(arg);
    if (!s) return;
    if (s->start) cudaEventDestroy(s->start);
    if (s->stop) cudaEventDestroy(s->stop);
    if (s->back) cudaStreamDestroy(s->back);
    delete s;
}
extern "C" void* open347() {
    auto s = new Streams{};
    if (cudaStreamCreateWithFlags(&s->back, cudaStreamNonBlocking) ||
        cudaEventCreateWithFlags(&s->start, cudaEventDisableTiming) ||
        cudaEventCreateWithFlags(&s->stop, cudaEventDisableTiming)) {
        close347(s);
        return nullptr;
    }
    return s;
}

#define RETURN_ON_FAILURE(api) do { auto status = (api); if (status != cudaSuccess) return int(status); } while (0)
extern "C" int sum347(void* source, void* output, void* device, void* host, unsigned* seq,
                      int rank, int bytes, int stride, int workers, cudaStream_t stream,
                      void* handle, int chunk, int variant) {
    // The next reduction starts after this participant's final H2D.
    // The CPU also waits for all eight start cursors before reusing output.
    if (!source || !output || !host || !device || !seq || !handle ||
        rank < 0 || rank >= 8 || bytes <= 0 || bytes > stride || bytes % 64 ||
        stride % 128 || workers < 1 || workers > 64 || chunk < 65536 ||
        chunk % 64 || variant != 0) return -1;
    auto s = static_cast<Streams*>(handle);
    auto mem = static_cast<char*>(host) + header347;
    auto shared = static_cast<Progress347*>(device);
    begin_sum<<<1,1,0,stream>>>(shared, seq, rank, bytes);
    RETURN_ON_FAILURE(cudaPeekAtLastError());
    RETURN_ON_FAILURE(cudaEventRecord(s->start, stream));
    RETURN_ON_FAILURE(cudaStreamWaitEvent(s->back, s->start));
    for (int offset = 0; offset < bytes; offset += chunk) {
        int n = std::min(chunk, bytes - offset);
        RETURN_ON_FAILURE(cudaMemcpyAsync(mem + rank * stride + offset,
            static_cast<char*>(source) + offset, n, cudaMemcpyDeviceToHost, stream));
        post_slice<<<1,1,0,stream>>>(shared, seq, rank, offset+n);
        RETURN_ON_FAILURE(cudaPeekAtLastError());
        consume_slice<<<1,64,0,s->back>>>(shared, seq, workers, offset+n);
        RETURN_ON_FAILURE(cudaPeekAtLastError());
        RETURN_ON_FAILURE(cudaMemcpyAsync(static_cast<char*>(output) + offset,
            mem + 8 * stride + offset, n, cudaMemcpyHostToDevice, s->back));
    }
    RETURN_ON_FAILURE(cudaEventRecord(s->stop, s->back));
    RETURN_ON_FAILURE(cudaStreamWaitEvent(stream, s->stop));
    return 0;
}
