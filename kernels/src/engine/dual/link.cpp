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

// Each worker pair owns an output stripe. The first socket folds its local
// contiguous ranks into FP32. Only FP32 partials cross to the second socket.
// The receiving worker then adds the remaining ranks in the original order.
struct Dual {
    std::atomic<bool> quit{false};
    std::atomic<int> ready{0};
    Flags *f;
    Cell slices[32]{};
    int stride,n,split,tile,pol;
    std::vector<std::thread> ts;
    template<int L,int R>
    static inline void sums(const __m256i* data,int step,__m256 &lo,__m256 &hi) {
        __m256i z=_mm256_setzero_si256();
        #pragma GCC unroll 8
        for(int r=L;r<R;r++) {
            auto v=_mm256_load_si256(data+step*r);
            lo=_mm256_add_ps(lo,_mm256_castsi256_ps(_mm256_unpacklo_epi16(z,v)));
            hi=_mm256_add_ps(hi,_mm256_castsi256_ps(_mm256_unpackhi_epi16(z,v)));
        }
    }
    template<bool producer,int border> void work(int k) {
        int cpu=(producer?0:64)+4*(k%16)+(k/16)*2+1;
        cpu_set_t mask;CPU_ZERO(&mask);CPU_SET(cpu,&mask);
        if(pthread_setaffinity_np(pthread_self(),sizeof(mask),&mask))abort();
        ready++;
        constexpr int first=producer?0:border,last=producer?border:8;
        uint32_t gen=0,off=0;
        auto end_spin=__rdtsc()+300000000;
        while(!quit.load(std::memory_order_relaxed)){
            uint64_t val=getc64(f->ready[first]);
            if((uint32_t)(val>>32)==gen){
                if(__rdtsc()<=end_spin)_mm_pause();else usleep(40);
                continue;
            }
            uint32_t bytes=(uint32_t)val;
            if(bytes&0x80000000u)off=0;
            bytes&=0x7fffffffu;
            if(uint32_t(val>>32)!=gen+1||bytes+off>uint32_t(stride)||bytes%64||!bytes){
                setc64(f->error,0xa1000000+k);return;
            }
            gen++;
            for(int r=first+1;r<last;r++){
                while(getc64(f->ready[r])!=val){
                    if(quit.load(std::memory_order_relaxed))return;
                    _mm_pause();
                }
            }
            auto *mem=(unsigned char*)f+HDR;
            auto *src=(__m256i*)(mem+off);
            auto *scratch=(__m256*)(mem+10*stride+2*off);
            auto *dst0=(__m256i*)(mem+9*stride+off);
            auto *dst1=(__m256i*)(mem+8*stride+off);
            const int jump=stride/32;
            int begin=(bytes/64)*k/n*2,finish=(bytes/64)*(k+1)/n*2;
            uint64_t flag=(uint64_t)gen<<32;
            for(int b=begin;b<finish;b+=tile) {
                int end=std::min(finish,b+tile);
                flag++;
                if(!producer) {
                    if(pol&2) {
                        for(int r=first;r<last;r++) for(int j=b;j<end;j+=4)
                            _mm_prefetch((char*)(src+j+r*jump),_MM_HINT_T0);
                    }
                    while(getc64(slices[k])<flag){
                        if(quit.load(std::memory_order_relaxed))return;
                        _mm_pause();
                    }
                }
                for(int j=b;j<end;j++) {
                    __m256 lo,hi;
                    if(producer) {
                        lo=_mm256_setzero_ps();hi=_mm256_setzero_ps();
                    }else {
                        lo=_mm256_load_ps((float*)(scratch+j*2));
                        hi=_mm256_load_ps((float*)(scratch+j*2+1));
                    }
                    sums<first,last>(src+j,jump,lo,hi);
                    if(producer) {
                        if(pol&4) {
                            _mm256_stream_ps((float*)(scratch+j*2),lo);
                            _mm256_stream_ps((float*)(scratch+j*2+1),hi);
                        }else{
                            _mm256_store_ps((float*)(scratch+j*2),lo);
                            _mm256_store_ps((float*)(scratch+j*2+1),hi);
                        }
                    }else{
                        auto v=_mm256_packus_epi32(bf16(lo),bf16(hi));
                        if(pol&8)_mm256_stream_si256(dst0+j,v);
                        if(pol&1)_mm256_stream_si256(dst1+j,v);else _mm256_store_si256(dst1+j,v);
                    }
                }
                if(producer){
                    if(pol&4)_mm_sfence();
                    setc64(slices[k],flag);
                }
            }
            if(!producer){_mm_sfence();setc64(f->done[k],gen);}
            off+=bytes;
            end_spin=__rdtsc()+300000000;
        }
    }
    Dual(void *h,int st,int count,int first,int bytes,int policy):
        f((Flags*)h),stride(st),n(count),split(first),tile(bytes/32),pol(policy) {
        for(int k=0;k<n;k++){
            if(first==4) {
                ts.emplace_back(&Dual::work<true,4>,this,k);
                ts.emplace_back(&Dual::work<false,4>,this,k);
            }else{
                ts.emplace_back(&Dual::work<true,2>,this,k);
                ts.emplace_back(&Dual::work<false,2>,this,k);
            }
        }
        while(ready.load()!=2*n)usleep(35);
    }
    ~Dual(){quit.store(true);for(auto& t:ts)if(t.joinable())t.join();}
};
extern "C" void* dual_start(void *h,int stride,int pairs,int first,int length,int policy){
    if(!h||stride%128||pairs>32||pairs<1||length%64||length<64||(first!=4&&first!=2))return nullptr;
    return new Dual(h,stride,pairs,first,length,policy);
}
extern "C" void dual_stop(void* ctx){delete static_cast<Dual*>(ctx);}
