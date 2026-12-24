// Eight-rank ordered reduction on private host DMA buffers. The next
// transfer by each device depends on the previous receive in that stream.
#include "wave.h"
#include <immintrin.h>
#include <atomic>
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <pthread.h>
#include <sched.h>
#include <thread>
#include <vector>
#include <unistd.h>
namespace dma390 {
using U = unsigned long long;
inline __m256i bf16(__m256 v){
    __m256i bits=_mm256_castps_si256(v);
    auto odd=_mm256_and_si256(_mm256_srli_epi32(bits,16),_mm256_set1_epi32(1));
    auto rounded=_mm256_add_epi32(bits,_mm256_add_epi32(odd,_mm256_set1_epi32(32767)));
    auto nan=_mm256_castps_si256(_mm256_cmp_ps(v,v,_CMP_UNORD_Q));
    return _mm256_blendv_epi8(_mm256_srli_epi32(rounded,16),_mm256_set1_epi32(0x7fff),nan);
}

inline __m256i sum(Region* h,int index) {
    __m256 a=_mm256_setzero_ps(),b=_mm256_setzero_ps();
    auto z=_mm256_setzero_si256();
    #pragma GCC unroll 8
    for(int r=0;r<8;r++) {
        auto v=_mm256_load_si256(reinterpret_cast<const __m256i*>(h->inputs[r])+index);
        a=_mm256_add_ps(a,_mm256_castsi256_ps(_mm256_unpacklo_epi16(z,v)));
        b=_mm256_add_ps(b,_mm256_castsi256_ps(_mm256_unpackhi_epi16(z,v)));
    }
    return _mm256_packus_epi32(bf16(a),bf16(b));
}

inline U read(Word& w){return __atomic_load_n(&w.v,__ATOMIC_ACQUIRE);}
inline void write(Word& w,U n){__atomic_store_n(&w.v,n,__ATOMIC_RELEASE);}

struct Workers {
    Region* h;
    int tasks,per,placement,policy,expected;
    std::vector<std::thread> group;
    std::thread watch;
    std::atomic<bool> stopped{false};
    alignas(128) std::atomic<bool> fault{false};
    alignas(128) std::atomic<int> started{0};
    alignas(128) std::atomic<int> complete{0};

    Workers(Region* mem,int bands,int workers,int aff,int flags,int rounds):
        h(mem),tasks(bands),per(workers),placement(aff),policy(flags),expected(rounds) {
        try {
            for(int i=0;i<tasks*per;i++) group.emplace_back(&Workers::run,this,i);
            while(started.load()<tasks*per) usleep(40);
            watch=std::thread([this]{
                while(!stopped.load()) {
                    if(fault.load()) {
                        for(int j=0;j<tasks;j++) for(int i=0;i<8;i++) write(h->enter[j][i],0);
                    }
                    usleep(100);
                }
            });
        } catch(...) {
            fault.store(true);
            join();
            throw;
        }
    }

    void join(){
        for(auto& t:group)if(t.joinable())t.join();
        stopped.store(true);
        if(watch.joinable())watch.join();
    }
    bool expired(U start) {
        if(fault.load(std::memory_order_relaxed))return true;
        if(__rdtsc()-start<15000000000ULL)return false;
        fault.store(true);
        return true;
    }

    void run(int id) {
        int cpu=64+(id%16)*4+3-id/16;
        if(placement==1) cpu=(id%16)*4+3-id/16;
        if(placement==2) cpu=(id%2)*64+((id/2)%16)*4+3-id/32;
        if(placement==3) cpu=(id%4?64:0)+(id/4)*4+(id%4);
        cpu_set_t cores;
        CPU_ZERO(&cores);
        CPU_SET(cpu,&cores);
        if(pthread_setaffinity_np(pthread_self(),sizeof(cores),&cores)) fault.store(true);
        started.fetch_add(1);
        int band=id/per, local=id%per;
        Word& released=h->enter[MT-1][band];
        for(int gen=1;gen<=expected;gen++) {
            U begin=__rdtsc();
            U bytes=0;
            for(int i=0;i<8;i++) {
                int peer=(i+id)%8;
                U message=0;
                while(!(message=read(h->enter[band][peer]))) {
                    if(expired(begin))return;
                    _mm_pause();
                }
                if(i && message!=bytes) {fault.store(true);return;}
                bytes=message;
            }
            if(!bytes || bytes%64 || bytes>WIDTH) {fault.store(true);return;}
            int total=bytes/64;
            int start=band*total/tasks,stop=(band+1)*total/tasks;
            int left=2*(start+local*(stop-start)/per);
            int right=2*(start+(local+1)*(stop-start)/per);
            auto* out=reinterpret_cast<__m256i*>(h->output);
            for(int k=left;k<right;k+=2) {
                if((policy&2) && k+8<right) {
                    for(int r=0;r<8;r++)
                        _mm_prefetch(reinterpret_cast<const char*>(h->inputs[r])+(k+8)*32,_MM_HINT_T0);
                }
                auto a=sum(h,k),b=sum(h,k+1);
                if(policy&1) {
                    _mm256_stream_si256(out+k,a);
                    _mm256_stream_si256(out+k+1,b);
                } else {
                    _mm256_store_si256(out+k,a);
                    _mm256_store_si256(out+k+1,b);
                }
            }
            if(policy&1)_mm_sfence();
            write(h->exit[id],gen);
            if(local==0) {
                for(int i=1;i<per;i++) {
                    while(read(h->exit[id+i])!=U(gen)) {
                        if(expired(begin))return;
                        _mm_pause();
                    }
                }
                for(int i=0;i<8;i++)write(h->enter[band][i],0);
                write(released,gen);
            } else {
                while(read(released)!=U(gen)) {
                    if(expired(begin))return;
                    _mm_pause();
                }
            }
        }
        complete.fetch_add(1);
    }
};
}

extern "C" void* begin390(Region* mem,int bands,int per,int where,int flags,int steps) {
    if(!mem||bands<1||bands>4||per<1||bands*per>48||steps<1||steps>4096)return nullptr;
    try {
        auto* workers=new dma390::Workers(mem,bands,per,where,flags,steps);
        if(workers->fault.load()) {
            workers->join();
            delete workers;
            return nullptr;
        }
        return workers;
    }catch(...){return nullptr;}
}
extern "C" int finish390(void* ctx) {
    auto* workers=static_cast<dma390::Workers*>(ctx);
    if(!workers)return -1;
    workers->join();
    int mismatch=workers->fault.load()||workers->complete.load()!=workers->tasks*workers->per;
    delete workers;
    return mismatch;
}
