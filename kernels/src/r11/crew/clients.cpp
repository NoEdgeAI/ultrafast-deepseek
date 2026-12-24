// Standalone NUMA experiment, omitted from normal serving. The workers poll
// system-release flags and sum ordered BF16 inputs in FP32, per 64-byte line.
#include "wave.h"
#include <immintrin.h>
#include <thread>
#include <atomic>
#include <sched.h>
#include <pthread.h>
#include <vector>
#include <unistd.h>
#include <cstdio>
#include <cmath>
namespace cpu14{
using u=unsigned long long;
static inline u read(const Word *v){return __atomic_load_n(&v->v,__ATOMIC_ACQUIRE);}
static inline void publish(Word *p,u v){__atomic_store_n(&p->v,v,__ATOMIC_RELEASE);}
static inline __m256i narrow(__m256 x){
    auto a=_mm256_castps_si256(x);
    auto lsb=_mm256_and_si256(_mm256_srli_epi32(a,16),_mm256_set1_epi32(1));
    auto add=_mm256_add_epi32(lsb,_mm256_set1_epi32(0x7fff));
    auto bits=_mm256_srli_epi32(_mm256_add_epi32(a,add),16);
    auto nan=_mm256_castps_si256(_mm256_cmp_ps(x,x,_CMP_UNORD_Q));
    return _mm256_blendv_epi8(bits,_mm256_set1_epi32(0x7fff),nan);
}
template<int N>
static inline void line(const __m256i *source,__m256i *out,int q,bool streaming){
    __m256 sum[4]={};
    const auto z=_mm256_setzero_si256();
    #pragma GCC unroll 8
    for(int rank=0;rank<N;rank++){
        auto v=source+rank*WIDTH/32+q;
        __m256i a=_mm256_load_si256(v),b=_mm256_load_si256(v+1);
        sum[0]=_mm256_add_ps(sum[0],_mm256_castsi256_ps(_mm256_unpacklo_epi16(z,a)));
        sum[1]=_mm256_add_ps(sum[1],_mm256_castsi256_ps(_mm256_unpackhi_epi16(z,a)));
        sum[2]=_mm256_add_ps(sum[2],_mm256_castsi256_ps(_mm256_unpacklo_epi16(z,b)));
        sum[3]=_mm256_add_ps(sum[3],_mm256_castsi256_ps(_mm256_unpackhi_epi16(z,b)));
    }
    auto lo=_mm256_packus_epi32(narrow(sum[0]),narrow(sum[1]));
    auto hi=_mm256_packus_epi32(narrow(sum[2]),narrow(sum[3]));
    if(streaming){_mm256_stream_si256(out+q,lo);_mm256_stream_si256(out+q+1,hi);}
    else {_mm256_store_si256(out+q,lo);_mm256_store_si256(out+q+1,hi);}
}
struct Workers{
    Region*h;
    Plan p;
    int bind;
    alignas(128)std::atomic<bool> end{false};
    alignas(128)std::atomic<int> ready{0};
    std::vector<std::thread>pool;
    Workers(Region*m,Plan a,int b):h(m),p(a),bind(b){
        try{
            for(int t=0;t<p.nw;t++)pool.emplace_back(&Workers::worker,this,t);
        }catch(...){stop();throw;}
        while(ready.load()!=p.nw)usleep(30);
    }
    void stop(){end.store(true);for(auto&t:pool)if(t.joinable())t.join();}
    ~Workers(){stop();}
    void worker(int w){
        int cpu;
        if(p.nr==2)cpu=16+w;
        else if(bind==1)cpu=w<16?112+w:65+(w-16)*2;
        else if(bind==2)cpu=64+(w%16)*4+3-(w/16);
        else if(bind==3)cpu=64+(w%16)*4+2-(w/16);
        else cpu=64+w;
        cpu_set_t s;
        CPU_ZERO(&s);CPU_SET(cpu,&s);
        int err=pthread_setaffinity_np(pthread_self(),sizeof(s),&s);
        if(err){publish(&h->fault[0],0xa5000000u+w);ready.fetch_add(1);return;}
        // Keep FP32 subnormals and round to nearest. No reassociation is allowed.
        _mm_setcsr(0x1f80);
        ready.fetch_add(1);
        const int per=p.nw/p.send;
        const int part=w/per;
        const Word *flags=h->enter[part];
        unsigned gen=0;
        const int probe=w%p.nr;
        const __m256i*src=(const __m256i*)h->inputs;
        __m256i*dst=(__m256i*)h->output;
        const bool hint=p.tuning&1, stream=p.tuning&2;
        u prior=__rdtsc();
        while(!end.load(std::memory_order_relaxed)){
            const u x=read(flags+probe);
            if((unsigned)(x>>32)==gen){
                u delta=__rdtsc()-prior;
                if(delta<=24000000ULL)_mm_pause();
                else if(delta<=240000000ULL)usleep(60);
                else usleep(700);
                continue;
            }
            int bytes=unsigned(x);
            if(unsigned(x>>32)!=gen+1||bytes%64||bytes>WIDTH||bytes<40960){
                publish(&h->fault[0],0xa6000000u+w);return;
            }
            gen++;
            // Distribute the first check across workers to avoid waiting
            // serially for one late rank before looking at all other tickets.
            while(true){
                int matched=1;
                for(int r=0;r<p.nr;r++)matched&=read(flags+r)==x;
                if(matched)break;
                if(end.load(std::memory_order_relaxed))return;
                _mm_pause();
            }
            const int begin=2*((bytes/64)*w/p.nw),finish=2*((bytes/64)*(w+1)/p.nw);
            for(int q=begin;q<finish;q+=2){
                if(hint&&q+8<finish){
                    #pragma GCC unroll 8
                    for(int r=0;r<p.nr;r++)_mm_prefetch((const char*)(src+q+8+r*WIDTH/32),_MM_HINT_T0);
                }
                if(p.nr==8)line<8>(src,dst,q,stream);else line<2>(src,dst,q,stream);
            }
            _mm_sfence();publish(h->exit+w,x);
            prior=__rdtsc();
        }
    }
};
}
extern "C" void *pool14(void *base,Plan p,int bind){
    if((p.nr!=2&&p.nr!=8)||p.nw<4||p.nw>32||p.send<1||p.send>16||p.nw%p.send||p.tuning<0||p.tuning>3)return nullptr;
    return new cpu14::Workers((Region*)base,p,bind);
}
extern "C" void stop14(void*p){delete (cpu14::Workers*)p;}
