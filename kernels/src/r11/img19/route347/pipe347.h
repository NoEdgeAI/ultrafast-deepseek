#pragma once

#include <stdint.h>
#include <stddef.h>

// A dedicated page for one TP8 activation transport. Producer and consumer
// cursors use monotonically increasing round + byte offset, one writer each.
struct alignas(128) Cursor347 {
    uint64_t value;
};

struct Progress347 {
    Cursor347 size[8];
    Cursor347 sent[8];
    Cursor347 reduced[64];
    Cursor347 fault;
};
constexpr int header347 = 16384;
static_assert(sizeof(Progress347) <= header347);

extern "C" void* team347(void* area, int stride, int chunk, int threads, int workers0, int policy);
extern "C" void stop347(void* team);

#ifdef __CUDACC__
#include <cuda_runtime.h>
extern "C" void* open347();
extern "C" void close347(void* pipe);
extern "C" int sum347(void* source, void* output, void* device, void* host, unsigned* seq,
                      int rank, int bytes, int stride, int workers, cudaStream_t stream,
                      void* handle, int chunk, int variant);
#endif
