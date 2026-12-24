#include "wave.h"
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <immintrin.h>
#include <thread>
#include <atomic>
#include <vector>
#include <sched.h>
#include <unistd.h>
#include <pthread.h>

constexpr int NRANK=NR;
#include "add.inc"
inline uint64_t get(Word& cell) {return __atomic_load_n(&cell.v,__ATOMIC_ACQUIRE);}
inline void pub(Word& cell,uint64_t v) {__atomic_store_n(&cell.v,v,__ATOMIC_RELEASE);}
struct Crew {
    Plan plan;
    Region* mem;
    std::atomic<int> arrived{0};
    std::atomic<bool> quit{false};
    std::vector<std::thread> threads;
    int aff;
    Crew(void* host,Plan p,int affinity):plan(p),mem((Region*)host),aff(affinity){
        for(int t=0;t<plan.nw;t++)threads.emplace_back(&Crew::serve,this,t);
        while(arrived.load()!=plan.nw) usleep(30);
    }
    ~Crew(){quit.store(true);for(auto& t:threads)t.join();}
    void serve(int t) {
        int cpu=(aff==0)?64+4*(t%16)+2-((t/16)&1)+((t/32)&1):
                (aff==1)?(64+t*2)%128:
                (aff==2)?4*(t%16)+2+t/16:
                (aff==3)?64+4*(t%16)+3-t/16:
                (aff==4)?112+(t%16):aff+t;
        cpu_set_t set;CPU_ZERO(&set);CPU_SET(cpu,&set);
        int status=pthread_setaffinity_np(pthread_self(),sizeof(set),&set);
        if(status!=0)std::fprintf(stderr,"CPU binding error %d on core %d\n",status,cpu);
        arrived.fetch_add(1);
        const int shards=std::max(1,plan.send);
        const int per=plan.nw/shards;
        auto *inputs=(const __m256i*)mem->inputs;
        auto *out=(__m256i*)mem->output;
        int stripe=t/per;
        auto* flags=mem->enter[stripe];
        unsigned generation=0;
        uint64_t last=__rdtsc();
        // Each output segment belongs to exactly one CPU worker.
        while(!quit.load(std::memory_order_relaxed)){
            uint64_t a=get(flags[0]);
            if(unsigned(a>>32)==generation){
                auto diff=__rdtsc()-last;
                if(diff<12000000)_mm_pause();
                else if(diff<320000000)usleep(65);
                else usleep(1600);
                continue;
            }
            if(unsigned(a>>32)!=generation+1||unsigned(a)>WIDTH||unsigned(a)%64){
                pub(mem->fault[0],0xbc000000+t);return;
            }
            generation++;
            int length=int(a);
            int lo=2*((length/64)*t/plan.nw);
            int hi=2*((length/64)*(t+1)/plan.nw);
            for(int r=1;r<plan.nr;r++){
                while(get(flags[r])!=a){
                    if(quit.load(std::memory_order_relaxed))return;
                    _mm_pause();
                }
            }
            for(int j=lo;j<hi;j+=2){
                if((plan.tuning&1) && j+10<hi){
                    #pragma GCC unroll 8
                    for(int r=0;r<NR;r++)_mm_prefetch((const char*)(inputs+r*WIDTH/32+j+10),_MM_HINT_T0);
                }
                auto x=accum(inputs+j,WIDTH/32);
                auto y=accum(inputs+j+1,WIDTH/32);
                if(plan.tuning&2){
                    _mm256_stream_si256(out+j,x);
                    _mm256_stream_si256(out+j+1,y);
                }else{
                    _mm256_store_si256(out+j,x);
                    _mm256_store_si256(out+j+1,y);
                }
            }
            _mm_sfence();
            pub(mem->exit[t],a);
            last=__rdtsc();
        }
    }
};
extern "C" void* wave_open(void *base,Plan plan,int aff){
 if(plan.nw<=0||plan.nw>MT||plan.send<0||plan.nw%std::max(1,plan.send))return nullptr;
 return new Crew(base,plan,aff);
}
extern "C" void wave_close(void* p){delete (Crew*)p;}
