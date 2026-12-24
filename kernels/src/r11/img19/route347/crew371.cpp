#include "packet371.h"
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <pthread.h>
#include <thread>
#include <vector>
#include <unistd.h>
#include <sched.h>

namespace {
using namespace packet371;
using Vec=__m256i;
static Vec loadVec(const Bits* p) {
    Vec v;
    asm volatile("vmovdqa (%1), %0" : "=x"(v) : "r"(p) : "memory");
    return v;
}
static Vec plainVec(Vec v) {
    auto mask=_mm256_set1_epi64x(field);
    auto keep=_mm256_andnot_si256(mask,v);
    return _mm256_or_si256(keep,_mm256_andnot_si256(_mm256_slli_epi16(v,1),mask));
}
static Vec bf16(__m256 x) {
    Vec b=_mm256_castps_si256(x);
    Vec odd=_mm256_and_si256(_mm256_srli_epi32(b,16),_mm256_set1_epi32(1));
    Vec rounded=_mm256_add_epi32(b,_mm256_add_epi32(odd,_mm256_set1_epi32(0x7fff)));
    Vec nan=_mm256_castps_si256(_mm256_cmp_ps(x,x,_CMP_UNORD_Q));
    return _mm256_blendv_epi8(_mm256_srli_epi32(rounded,16),_mm256_set1_epi32(0x7fff),nan);
}

struct Group {
    Region* region;
    int rows,per,layout,rounds,hint,affinity,store;
    Bits base;
    std::vector<std::thread> pool;
    alignas(128) std::atomic<bool> abort{false};
    alignas(128) std::atomic<int> ready{0};
    alignas(128) std::atomic<int> finished{0};

    Group(Region* h,int m,int n,int stride,int loops,int distance,int cpu,int policy,Bits start)
        : region(h),rows(m),per(n),layout(stride),rounds(loops),hint(distance),
          affinity(cpu),store(policy),base(start) {
        try {
            for(int i=0;i<rows*per;i++) pool.emplace_back(&Group::worker,this,i);
            while(ready.load()<rows*per) usleep(40);
        } catch(...) {
            abort.store(true);
            join();
            throw;
        }
    }
    void join() {
        for(auto& t:pool) if(t.joinable())t.join();
    }
    bool expired(Bits start) {
        if(abort.load(std::memory_order_relaxed)) return true;
        if(__rdtsc()-start<5500000000ull) return false;
        abort.store(true);
        return true;
    }
    __attribute__((noinline)) Vec displaced(Vec v,int rank,int k,Bits step,Bits start) {
        alignas(32) Bits local[4];
        _mm256_store_si256(reinterpret_cast<Vec*>(local),v);
        auto src=reinterpret_cast<const Bits*>(region[1].inputs[rank]);
        for(int i=0;i<4;i++) {
            if(!(local[i]&extra)) {
                local[i]=plain(local[i]);
                continue;
            }
            for (;;) {
                Bits side=__atomic_load_n(src+k+i,__ATOMIC_ACQUIRE);
                if((side>>4)==step) {
                    local[i]=wide(local[i],side);
                    break;
                }
                if(expired(start)) return _mm256_setzero_si256();
                _mm_pause();
            }
        }
        return _mm256_load_si256(reinterpret_cast<const Vec*>(local));
    }
    inline bool reduce(int k,Bits step,Vec tag,Bits start) {
        constexpr int pitch=WIDTH/8;
        auto src=reinterpret_cast<const Bits*>(region->inputs[0])+k;
        Vec packet[8];
        Vec mask=_mm256_set1_epi64x(identity);
        Vec alt=_mm256_set1_epi64x(extra);
        Vec zero=_mm256_setzero_si256();
        unsigned missing=0;
        #pragma GCC unroll 8
        for(int r=0;r<8;r++) packet[r]=loadVec(src+r*pitch);
        #pragma GCC unroll 8
        for(int r=0;r<8;r++)
            missing|=unsigned(!_mm256_testz_si256(_mm256_xor_si256(packet[r],tag),mask))<<r;
        while(missing) {
            if(expired(start))return false;
            _mm_pause();
            unsigned test=missing;
            while(test) {
                int r=__builtin_ctz(test);
                auto v=loadVec(src+r*pitch);
                if(_mm256_testz_si256(_mm256_xor_si256(v,tag),mask)) {
                    packet[r]=v;
                    missing&=~(1u<<r);
                }
                test&=test-1;
            }
        }
        __m256 lo=_mm256_setzero_ps(),hi=lo;
        #pragma GCC unroll 8
        for(int r=0;r<8;r++) {
            Vec v=__builtin_expect(_mm256_testz_si256(packet[r],alt),1)?
                plainVec(packet[r]):displaced(packet[r],r,k,step,start);
            lo=_mm256_add_ps(lo,_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero,v)));
            hi=_mm256_add_ps(hi,_mm256_castsi256_ps(_mm256_unpackhi_epi16(zero,v)));
        }
        Vec result=_mm256_packus_epi32(bf16(lo),bf16(hi));
        auto dst=reinterpret_cast<Vec*>(region->output)+k/4;
        if(store) _mm256_stream_si256(dst,result);
        else _mm256_store_si256(dst,result);
        return true;
    }
    void worker(int id) {
        int cpu=64+(id%16)*4+3-id/16;
        if(affinity==1) cpu=(id%16)*4+3-id/16;
        if(affinity==2) cpu=(id%2)*64+((id/2)%16)*4+3-id/32;
        if(affinity==3) cpu=(id%4?64:0)+(id/4)*4+(id%4);
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu,&set);
        if(pthread_setaffinity_np(pthread_self(),sizeof(set),&set))abort.store(true);
        ready.fetch_add(1);
        int row=id/per,sub=id%per;
        int begin=layout ? sub : 160*sub/per;
        int end=layout ? 160 : 160*(sub+1)/per;
        int distance=layout ? per : 1;
        auto src=reinterpret_cast<Bits*>(region->inputs[0]);
        for(int i=1;i<=rounds;i++) {
            Bits step=base+i;
            Vec tag=_mm256_set1_epi64x(stamp(step));
            Bits start=__rdtsc();
            auto pilot=src+(id%8)*(WIDTH/8)+1280*row+8*begin;
            while(!fresh(__atomic_load_n(pilot,__ATOMIC_ACQUIRE),stamp(step))) {
                if(expired(start))return;
                _mm_pause();
            }
            for(int tile=begin;tile<end;tile+=distance) {
                int offset=1280*row+tile*8;
                if(hint && tile+hint*distance<end) {
                    for(int r=0;r<8;r++)
                        _mm_prefetch(reinterpret_cast<char*>(src+offset+r*(WIDTH/8)+hint*distance*8),_MM_HINT_T0);
                }
                if(!reduce(offset,step,tag,start)||!reduce(offset+4,step,tag,start))return;
            }
            if(store)_mm_sfence();
            __atomic_store_n(&region->exit[id].v,step,__ATOMIC_RELEASE);
        }
        finished.fetch_add(1);
    }
};
}

extern "C" void* crew371(Region* h,int m,int count,int layout,int rounds,int hint,
                          int affinity,int store,int enabled,unsigned long long base) {
    if(!h||!enabled||m<4||m>6||count<2||count>8||count*m>48||rounds<1||
       rounds>4096||layout<0||layout>1||hint<0||hint>8||affinity<0||affinity>3||
       store<0||store>1||base>=(1ull<<59))return nullptr;
    try {
        auto g=new Group(h,m,count,layout,rounds,hint,affinity,store,base);
        if(g->abort.load()) {
            g->join();
            delete g;
            return nullptr;
        }
        return g;
    }catch(...) {return nullptr;}
}
extern "C" int stop371(void* v) {
    if(!v)return -1;
    Group* g=static_cast<Group*>(v);
    g->join();
    int result=(g->abort.load()||g->finished.load()!=g->rows*g->per)?1:0;
    delete g;
    return result;
}
