// Optional CUPTI kernel activity on synthetic requests. Store only scheduling
// metadata and symbol names, never kernel arguments, buffers or model output.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cupti.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>
#include <unistd.h>

namespace {
struct Entry {
    uint64_t begin,end,node;
    uint32_t stream,graph;
    int gx,gy,gz,bx,by,bz;
    std::string symbol;
};
std::mutex guard;
std::vector<Entry> entries;
constexpr size_t capacity = 262144;
constexpr size_t batchBytes = 4<<20;
std::atomic<unsigned long long> lost{0};
bool enabled=false;
bool installed=false;

void CUPTIAPI allocate(uint8_t** block, size_t* size, size_t* limit) {
    *limit=0;
    *block=static_cast<uint8_t*>(std::aligned_alloc(64,batchBytes));
    *size=*block ? batchBytes : 0;
}

void CUPTIAPI complete(CUcontext ctx,uint32_t stream,uint8_t* buf,size_t bytes,size_t valid) {
    if (valid && buf) {
        std::lock_guard<std::mutex> lock(guard);
        CUpti_Activity *event=nullptr;
        CUptiResult status;
        while ((status=cuptiActivityGetNextRecord(buf,valid,&event))==CUPTI_SUCCESS) {
            if (event->kind!=CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL &&
                event->kind!=CUPTI_ACTIVITY_KIND_KERNEL) continue;
            auto* info=reinterpret_cast<const CUpti_ActivityKernel9*>(event);
            if (entries.size()==capacity || !info->start || info->end<info->start || !info->name) {
                ++lost;
                continue;
            }
            size_t n=strnlen(info->name,220);
            entries.push_back({info->start,info->end,info->graphNodeId,info->streamId,info->graphId,
                info->gridX,info->gridY,info->gridZ,info->blockX,info->blockY,info->blockZ,
                std::string(info->name,n)});
        }
        if (status!=CUPTI_ERROR_MAX_LIMIT_REACHED) ++lost;
        size_t missed=0;
        if (cuptiActivityGetNumDroppedRecords(ctx,stream,&missed)==CUPTI_SUCCESS) lost+=missed;
    }
    free(buf);
}

template<int Stage> __global__ void boundary366() { __nanosleep(Stage); }
}

extern "C" int begin366() {
    if (enabled) return -1;
    if (!installed) {
        auto rc=cuptiActivityRegisterCallbacks(allocate,complete);
        if (rc!=CUPTI_SUCCESS) return int(rc);
        installed=true;
    }
    {
        std::lock_guard<std::mutex> lock(guard);
        entries.clear();
        entries.reserve(64000);
        lost=0;
    }
    auto rc=cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    if (rc!=CUPTI_SUCCESS) return int(rc);
    enabled=true;
    return 0;
}

extern "C" int mark366(int phase,cudaStream_t stream) {
    if (!enabled) return -1;
    #define MARK366(N) case N:boundary366<N><<<1,1,0,stream>>>();break
    switch(phase) {
        MARK366(2);MARK366(3);MARK366(4);MARK366(5);MARK366(6);MARK366(7);MARK366(8);
        MARK366(11);MARK366(12);MARK366(13);MARK366(14);MARK366(15);MARK366(16);
        MARK366(17);MARK366(18);MARK366(19);
        default:return -2;
    }
    #undef MARK366
    return int(cudaPeekAtLastError());
}

extern "C" int finish366(int fd) {
    if (!enabled) return -1;
    auto sync=cudaDeviceSynchronize();
    auto rc=cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    auto flush=cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
    enabled=false;
    if (sync!=cudaSuccess) return -3;
    if (rc!=CUPTI_SUCCESS) return int(rc);
    if (flush!=CUPTI_SUCCESS) return int(flush);
    FILE* f=fdopen(dup(fd),"w");
    if (!f) return -4;
    std::lock_guard<std::mutex> lock(guard);
    std::sort(entries.begin(),entries.end(),[](const Entry& a,const Entry& b){return a.begin<b.begin;});
    uint64_t zero=entries.empty()?0:entries.front().begin;
    std::fprintf(f,"t_ns,duration_ns,stream,graph,node,gx,gy,gz,bx,by,bz,symbol\n");
    for (auto& a:entries) {
        for (auto& c:a.symbol) {
            if (!(c>='a'&&c<='z') && !(c>='A'&&c<='Z') && !(c>='0'&&c<='9') && c!='_') c='_';
        }
        std::fprintf(f,"%llu,%llu,%u,%u,%llu,%d,%d,%d,%d,%d,%d,%s\n",
            static_cast<unsigned long long>(a.begin-zero),
            static_cast<unsigned long long>(a.end-a.begin),a.stream,a.graph,
            static_cast<unsigned long long>(a.node),a.gx,a.gy,a.gz,a.bx,a.by,a.bz,a.symbol.c_str());
    }
    int bad=ferror(f);
    if (std::fclose(f) || bad) return -5;
    return (lost || entries.empty())?-6:0;
}
