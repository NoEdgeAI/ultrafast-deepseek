#include "link.h"
#include <immintrin.h>
#include <atomic>
#include <thread>
#include <vector>
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <sched.h>
#include <pthread.h>
#include <unistd.h>
#include <cstring>
#include <time.h>
static inline uint64_t getc64(Cell &v){ return __atomic_load_n(&v.value,__ATOMIC_ACQUIRE); }
static inline void setc64(Cell &v,uint64_t x){ __atomic_store_n(&v.value,x,__ATOMIC_RELEASE); }
static inline __m256i bf16(__m256 v){
    auto a=_mm256_castps_si256(v);
    auto lsb=_mm256_and_si256(_mm256_srli_epi32(a,16),_mm256_set1_epi32(1));
    auto rounded=_mm256_add_epi32(a,_mm256_add_epi32(lsb,_mm256_set1_epi32(0x7fff)));
    auto result=_mm256_srli_epi32(rounded,16);
    auto nan=_mm256_castps_si256(_mm256_cmp_ps(v,v,_CMP_UNORD_Q));
    return _mm256_blendv_epi8(result,_mm256_set1_epi32(0x7fff),nan);
}
static inline __m256i accum(const __m256i *src,size_t stride){
    const auto zero=_mm256_setzero_si256();
    auto a=_mm256_load_si256(src);
    __m256 lo=_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero,a));
    __m256 hi=_mm256_castsi256_ps(_mm256_unpackhi_epi16(zero,a));
    #pragma GCC unroll 7
    for(int r=1;r<NRANK;r++){
        a=_mm256_load_si256(src+stride*r);
        lo=_mm256_add_ps(lo,_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero,a)));
        hi=_mm256_add_ps(hi,_mm256_castsi256_ps(_mm256_unpackhi_epi16(zero,a)));
    }
    return _mm256_packus_epi32(bf16(lo),bf16(hi));
}
static inline void sumrows(unsigned char* mem, size_t stride, int bytes, int rank,int workers, int nt){
    size_t chunks=bytes/64;
    size_t lo=chunks*rank/workers,hi=chunks*(rank+1)/workers;
    auto *src=(const __m256i*)mem; auto *dst=(__m256i*)(mem+stride*8);
    for(size_t j=2*lo;j<2*hi;j+=2){
        if(nt&2){
            for(int r=0;r<8;r++)_mm_prefetch((const char*)(src+r*(stride/32)+j+12),_MM_HINT_T0);
        }
        auto a=accum(src+j,stride/32);auto b=accum(src+j+1,stride/32);
        if(nt&8){
            auto *other=(__m256i*)(mem+9*stride);
            _mm256_stream_si256(other+j,a);_mm256_stream_si256(other+j+1,b);
        }
        if(nt&1){_mm256_stream_si256(dst+j,a); _mm256_stream_si256(dst+j+1,b);}
        else {_mm256_store_si256(dst+j,a);_mm256_store_si256(dst+j+1,b);}
    }
    _mm_sfence();
}
struct Team {
    std::atomic<bool> quit{false};
    std::atomic<int> ready{0};
    Flags *f;
    std::vector<std::thread> ts;
    int n,stride,aff,pol;
    void work(int tid){
        static constexpr int place[32]={112,116,120,124,113,117,121,125,114,118,122,126,115,119,123,127,16,20,24,28,48,52,56,60,17,21,25,29,49,53,57,61};
        int cpu=aff>=0?aff+tid:place[tid];
        if(aff==-2)cpu=(tid%4==3)?(16+tid/4):place[(tid-tid/4)%16];
        if(aff==-3)cpu=64+2*tid;
        if(aff==-4)cpu=112+tid;
        if(aff==-5)cpu=80+tid;
        if(aff==-6)cpu=16+tid;
        if(aff==-7)cpu=64+4*(tid%16)+2+tid/16;
        if(aff==-8)cpu=tid<16?place[tid]:64+4*(tid-16)+3;
        if(aff==-9)cpu=tid<16?place[tid]:16+(tid-16);
        if(aff==-10)cpu=(tid%2==0?0:64)+4*(tid/2)+3;
        if(aff==-11)cpu=(tid%4==3?0:64)+4*(tid/2%16)+2+(tid%2);
        if(aff==-12)cpu=(tid%2==0?0:64)+2+4*(tid/2);
        if(aff==-13)cpu=tid%2==0?16+tid/2:112+tid/2;
        if(aff==-14)cpu=tid%4==3?16+tid/4:(64+((tid-tid/4)%16)*4+2+(tid-tid/4)/16);
        if(aff==-15)cpu=tid<n/2?4*tid+3:64+4*(tid-n/2)+3;
        if(aff<-100){
            int first=-aff-100;
            int j=tid<first?tid:tid-first;
            cpu=(tid<first?0:64)+(j%16)*4+1+2*(j/16);
        }
        cpu_set_t mask;CPU_ZERO(&mask);CPU_SET(cpu,&mask);
        if(pthread_setaffinity_np(pthread_self(),sizeof(mask),&mask))fprintf(stderr,"affinity failed cpu %d\n",cpu);
        ready.fetch_add(1);
        uint32_t gen=0,offset=0;
        uint64_t end_spin=__rdtsc()+65000000;
        while(!quit.load(std::memory_order_relaxed)){
            uint64_t val=getc64(f->ready[0]);
            if((uint32_t)(val>>32)==gen){
                uint64_t now=__rdtsc();
                if(now<end_spin){_mm_pause();}
                else if(now-end_spin < 600000000){usleep(60);}
                else {usleep(1600);}
                continue;
            }
            uint32_t length=(uint32_t)val;
            if(length&0x80000000u)offset=0;
            length&=0x7fffffffu;
            if(uint32_t(val>>32)!=gen+1||length+offset>uint32_t(stride)||length%64||!length){
                setc64(f->error,0xdead0000+tid);return;
            }
            gen++;
            for(int peer=1;peer<8;peer++){
                uint64_t other;
                while((other=getc64(f->ready[peer]))!=val){
                    if(quit.load(std::memory_order_relaxed))return;
                    if((uint32_t)(other>>32)==gen){setc64(f->error,0xdead1000+tid);return;}
                    _mm_pause();
                }
            }
            sumrows((unsigned char*)f+HDR+offset,stride,length,tid,n,(length>131072?pol:pol&8));
            offset+=length;
            if((pol&4)&&tid==0){
                for(int j=1;j<n;j++){
                    while(getc64(f->done[j])!=gen){
                        if(quit.load(std::memory_order_relaxed))return;
                        _mm_pause();
                    }
                }
            }
            setc64(f->done[tid],gen);
            end_spin=__rdtsc()+65000000;
        }
    }
    Team(void* ptr,int st,int count,int cpu,int policy):f((Flags*)ptr),n(count),stride(st),aff(cpu),pol(policy){
        for(int k=0;k<n;k++)ts.emplace_back(&Team::work,this,k);
        while(ready.load()!=n)usleep(25);
    }
    ~Team(){quit.store(true);for(auto& t:ts)if(t.joinable())t.join();}
};
extern "C" void* cpu_start(void* ptr,int stride,int n,int affinity,int policy){
    if(n<=0||n>MAX_NT||stride%128 ||uintptr_t(ptr)%128)return nullptr;
    return new Team(ptr,stride,n,affinity,policy);
}
extern "C" void cpu_release(void* h){delete static_cast<Team*>(h);}
