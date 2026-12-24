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
