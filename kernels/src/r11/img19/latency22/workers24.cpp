// Scratch benchmark only. Every job has a fixed width and a fixed total
// number of GPU graph replays. No persistent helper when the job returns.
#include "lane24.h"
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>
#include <sched.h>
#include <pthread.h>
#include <cstdio>
#include <cstring>
#include <cassert>
#include <cmath>
#include <cstdint>
namespace service24 {
using V=__m256i;
inline V read4(const Q*p){
    V v;
    asm volatile("vmovdqa (%1),%0" : "=x"(v) : "r"(p) : "memory");
    return v;
}
inline V restore(V v){
    auto exp=_mm256_and_si256(v,_mm256_set1_epi64x(zero));
    auto cold=_mm256_cmpeq_epi16(exp,_mm256_setzero_si256());
    auto inc=_mm256_andnot_si256(cold,_mm256_set1_epi64x(low));
    return _mm256_add_epi16(_mm256_andnot_si256(_mm256_set1_epi64x(bits),v),inc);
}
inline V bf(__m256 z){
    auto val=_mm256_castps_si256(z);
    auto half=_mm256_and_si256(_mm256_srli_epi32(val,16),_mm256_set1_epi32(1));
    auto r=_mm256_add_epi32(val,_mm256_add_epi32(half,_mm256_set1_epi32(0x7fff)));
    auto nan=_mm256_cmp_ps(z,z,_CMP_UNORD_Q);
    return _mm256_blendv_epi8(_mm256_srli_epi32(r,16),_mm256_set1_epi32(0x7fff),_mm256_castps_si256(nan));
}
inline bool complete(V v,V stamp){
    V x=_mm256_xor_si256(v,stamp),mask=_mm256_set1_epi64x(route);
    return _mm256_testz_si256(x,mask);
}
inline V encode(V v,V tag,const Q *src,Q *extra,Q step){
    // Four groups of four words encoded as independent cells.
    V e=_mm256_and_si256(v,_mm256_set1_epi16(0x7f80));
    V nil=_mm256_cmpeq_epi16(e,_mm256_setzero_si256());
    V inc=_mm256_andnot_si256(nil,_mm256_set1_epi16(0x1f80));
    V narrow=_mm256_sub_epi16(e,inc);
    V mask=_mm256_set1_epi16((short)0xc000);
    V collision=_mm256_cmpeq_epi16(e,_mm256_set1_epi16(0x1f80));
    if(__builtin_expect(_mm256_testz_si256(mask,_mm256_or_si256(narrow,collision)),1)){
        return _mm256_or_si256(_mm256_sub_epi16(v,inc),tag);
    }
    alignas(32) Q packet[4],bits_[4];
    _mm256_store_si256((V*)bits_,v);
    for(int k=0;k<4;k++){
        packet[k]=pack(bits_[k],stamp(step));
        if(packet[k]&rare)__atomic_store_n(extra+k,side(bits_[k],step),__ATOMIC_RELEASE);
    }
    return _mm256_load_si256((const V*)packet);
}
struct Params{
    Region* h;
    int cards,workers,n,policy,affinity,rounds,hint;
    alignas(128) std::atomic<bool> abort{false};
    alignas(128) std::atomic<int> ready{0};
    std::vector<std::thread> workers_;
    Params(Region*sh,int devices,int teams,int packets,int type,int numa,int total,int prefetch):
        h(sh),cards(devices),workers(teams),n(packets),policy(type),affinity(numa),rounds(total),hint(prefetch){
        try{
            for(int j=0;j<workers;j++)workers_.emplace_back([=]{loop(j);});
            auto start=__rdtsc();
            while(ready.load(std::memory_order_acquire)<workers && !abort.load()){
                if(__rdtsc()-start>4000000000ull){abort.store(true);break;}
                std::this_thread::yield();
            }
        }catch(...){abort.store(true);}
    }
    void join(){for(auto& t:workers_)if(t.joinable())t.join();}
    void loop(int w){
        unsigned fp=_mm_getcsr();
        _mm_setcsr(0x1f80); // RNE, no DAZ, no FTZ
        int core=cards==2?24+w:64+w;
        if(affinity==1&&cards==8)core=64+4*(w%16)+((w/16+1)%4);
        if(affinity==2&&cards==8)core=w%4==0?28+w/4:64+w;
        if(affinity==3&&cards==8)core=64+((w*13+3)&63);
        cpu_set_t set;CPU_ZERO(&set);CPU_SET(core,&set);
        if(pthread_setaffinity_np(pthread_self(),sizeof(set),&set)){abort.store(true);return;}
        int begin=8*((n/8)*w/workers),end=8*((n/8)*(w+1)/workers);
        ready.fetch_add(1,std::memory_order_release);
        if(cards==8)execute<8>(w,begin,end);else execute<2>(w,begin,end);
        _mm_setcsr(fp);
    }
    bool stopped(Q start){
        if(__builtin_expect(abort.load(std::memory_order_relaxed),0))return true;
        if(__rdtsc()-start>5400000000ull){abort.store(true);return true;}
        return false;
    }
    __attribute__((noinline)) V rare_values(V v,int rank,int where,Q step,Q start){
        alignas(32) Q data[4];
        _mm256_store_si256((V*)data,v);
        for(int i=0;i<4;i++){
            if(data[i]&rare){
                Q*s=(Q*)h[1].inputs[rank]+where+i;
                for(;;){
                    Q u=__atomic_load_n(s,__ATOMIC_ACQUIRE);
                    if((u>>4)==step){data[i]=merge(data[i],u);break;}
                    if(stopped(start))return _mm256_setzero_si256();
                    _mm_pause();
                }
            }else data[i]=ordinary(data[i]);
        }
        return _mm256_load_si256((V*)data);
    }
    template<int N>bool line(int at,Q step,V tag,Q since){
        V z=_mm256_setzero_si256();
        V escape=_mm256_set1_epi64x(rare);
        const Q*base=(const Q*)h[0].inputs[0]+at;
        constexpr int stride=WIDTH/8;
        if(hint&&at+hint<n)
            for(int r=0;r<N;r++)_mm_prefetch((const char*)(base+r*stride+hint),_MM_HINT_T0);
        // Issue all initial reads first; replay only the missing vectors.
        V a[N];int todo=0;
        #pragma GCC unroll 8
        for(int r=0;r<N;r++)a[r]=read4(base+r*stride);
        #pragma GCC unroll 8
        for(int r=0;r<N;r++)todo|=int(!complete(a[r],tag))<<r;
        while(todo){
            if(stopped(since))return false;
            _mm_pause();
            int r=__builtin_ctz(todo);
            a[r]=read4(base+r*stride);
            if(complete(a[r],tag))todo&=todo-1;
        }
        __m256 lo=_mm256_setzero_ps(),hi=lo;
        #pragma GCC unroll 8
        for(int r=0;r<N;r++){
            V v=__builtin_expect(_mm256_testz_si256(a[r],escape),1)?restore(a[r]):rare_values(a[r],r,at,step,since);
            lo=_mm256_add_ps(lo,_mm256_castsi256_ps(_mm256_unpacklo_epi16(z,v)));
            hi=_mm256_add_ps(hi,_mm256_castsi256_ps(_mm256_unpackhi_epi16(z,v)));
        }
        V out=_mm256_packus_epi32(bf(lo),bf(hi));
        Q *dst=(Q*)h[0].output+at;
        if(policy==1){
            _mm256_store_si256((V*)dst,out);
        }else if(policy==2){
            _mm256_stream_si256((V*)dst,out);
        }else{
            V msg=encode(out,tag,nullptr,(Q*)h[1].output+at,step);
            alignas(32) Q packet[4];_mm256_store_si256((V*)packet,msg);
            #pragma GCC unroll 4
            for(int x=0;x<4;x++)__atomic_store_n(dst+x,packet[x],__ATOMIC_RELEASE);
        }
        return true;
    }
    template<int N>void execute(int w,int begin,int end){
        const Q*watch=(const Q*)h[0].inputs[w%N]+begin;
        for(int i=1;i<=rounds;i++){
            const Q step=i,stamp_=stamp(step);
            const V tag=_mm256_set1_epi64x(stamp_);
            Q since=__rdtsc();
            while((__atomic_load_n(watch,__ATOMIC_ACQUIRE)&route)!=stamp_){
                if(stopped(since))return;
                _mm_pause();
            }
            for(int at=begin;at<end;at+=4)if(!line<N>(at,step,tag,since))return;
            if(policy!=3){
                if(policy==2)_mm_sfence();
                __atomic_store_n(&h[0].exit[w].v,step,__ATOMIC_RELEASE);
            }
        }
        _mm_sfence();
    }
};
}
extern "C" void* threads24(Region*h,int devices,int workers,int n,int policy,int aff,int rounds,int hint){
    if(!h||workers<4||workers>48||policy<1||policy>3||!n||n%8||n>10240||rounds<=0||rounds>2048||
       (devices!=2&&devices!=8)||(devices==2&&workers>32)||hint<0||hint>128)return nullptr;
    auto* p=new service24::Params(h,devices,workers,n,policy,aff,rounds,hint);
    if(!p->abort.load())return p;
    p->join();delete p;return nullptr;
}
extern "C" int finish24(void* p){
    if(!p)return 1;
    auto *s=(service24::Params*)p;
    s->join();
    int code=s->abort.load()?1:0;delete s;return code;
}
#ifdef SELFTEST24
#include <random>
int main(){
    using namespace service24;
    std::mt19937_64 rng(74834124);
    unsigned long long n=0,x=0;
    for(int batch=0;batch<18;batch++)for(int i=0;i<65536;i++){
        alignas(32) Q input[4],mid[4],output[4],extra[4]={},test[4];
        Q step=1+Q(batch)*65536+i;
        for(int j=0;j<4;j++){
            input[j]=rng();
            if(batch<4)input[j]=(input[j]&~(0xffffull<<(16*batch)))|(Q(i)<<(16*batch));
            if(batch>=9)input[j]=(input[j]&0x807f807f807f807full)|0x3c80358040803900ull;
            if(batch==8)input[j]&=0x807f807f807f807full;
            mid[j]=pack(input[j],stamp(step));
            Q msg=mid[j],high=side(input[j],step);
            if(msg&rare)x++;
            output[j]=msg&rare?merge(msg,high):ordinary(msg);
            assert(input[j]==output[j]);
        }
        V a=_mm256_load_si256((const V*)input);
        V tag=_mm256_set1_epi64x(stamp(step));
        V packed=encode(a,tag,nullptr,extra,step);
        assert(complete(packed,tag));
        _mm256_store_si256((V*)test,packed);
        for(int j=0;j<4;j++){
            assert(test[j]==mid[j]);
            if(mid[j]&rare)assert(extra[j]==side(input[j],step));
        }
        if(_mm256_testz_si256(packed,_mm256_set1_epi64x(rare))){
            _mm256_store_si256((V*)output,restore(packed));
            assert(!std::memcmp(output,input,sizeof(input)));
        }
        n+=16;
    }
    printf("confirmed %llu values with %llu extended packets\n",n,x);
}
#endif
