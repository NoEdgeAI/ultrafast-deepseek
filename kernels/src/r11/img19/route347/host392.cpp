// Test-only BF16 reduction service. The original single-message worker and
// accumulator are linked into the same executable for the baseline runs.
#define cpu_start old_start392
#define cpu_release old_release392
#include "../../../engine/engram/link.cpp"
#undef cpu_start
#undef cpu_release

namespace direct392 {
struct Pool {
    Flags *slot;
    unsigned char* buffer;
    int count,stride,plan;
    std::vector<std::thread> workers;
    std::thread timer;
    alignas(128) std::atomic<int> ready{0};
    alignas(128) std::atomic<bool> quit{false};
    alignas(128) std::atomic<uint64_t> completed{0};

    void reduce(int id) {
        int core=64+4*(id%16)+2+id/16;
        cpu_set_t cpus;
        CPU_ZERO(&cpus);
        CPU_SET(core,&cpus);
        if(pthread_setaffinity_np(pthread_self(),sizeof(cpus),&cpus)) setc64(slot->error,1);
        ready.fetch_add(1);
        uint64_t n=0;
        while(!quit.load(std::memory_order_relaxed) && !getc64(slot->error)){
            uint64_t command=0;
            for(int i=0;i<8;i++) {
                int r=(i+id)%8;
                uint64_t v;
                while(!(v=getc64(slot->ready[r]))) {
                    if(quit.load(std::memory_order_relaxed)||getc64(slot->error))return;
                    _mm_pause();
                }
                if(i && v!=command) {setc64(slot->error,2);return;}
                command=v;
            }
            unsigned where=unsigned(command>>32);
            unsigned size=unsigned(command);
            if(!size||size%128||where%128||uint64_t(where)+size>unsigned(stride)){
                setc64(slot->error,3);
                return;
            }
            sumrows(buffer+where,stride,size,id,count,plan);
            setc64(slot->done[id],++n);
            if(!id) {
                for(int t=1;t<count;t++){
                    while(getc64(slot->done[t])!=n) {
                        if(quit.load(std::memory_order_relaxed)||getc64(slot->error))return;
                        _mm_pause();
                    }
                }
                for(int r=0;r<8;r++)setc64(slot->ready[r],0);
                completed.store(n,std::memory_order_release);
            } else {
                while(completed.load(std::memory_order_acquire)!=n) {
                    if(quit.load(std::memory_order_relaxed)||getc64(slot->error))return;
                    _mm_pause();
                }
            }
        }
    }

    void observe() {
        uint64_t value=0;
        int stalls=0;
        while(!quit.load()) {
            if(getc64(slot->error)) {
                for(auto& c:slot->ready)setc64(c,0);
                usleep(150);
                continue;
            }
            uint64_t fresh=completed.load();
            bool waiting=false;
            for(auto& c:slot->ready)waiting|=getc64(c)!=0;
            stalls=(fresh==value && waiting)?stalls+1:0;
            if(stalls>1000)setc64(slot->error,4);
            value=fresh;
            usleep(10000);
        }
    }

    Pool(void* area,int bytes,int n,int flags):slot(static_cast<Flags*>(area)),
        buffer(reinterpret_cast<unsigned char*>(area)+HDR),count(n),stride(bytes),plan(flags) {
        try {
            for(int i=0;i<n;i++)workers.emplace_back(&Pool::reduce,this,i);
            timer=std::thread(&Pool::observe,this);
        } catch(...) {
            shutdown();
            throw;
        }
        while(ready.load()<count)usleep(45);
    }
    void shutdown() {
        quit.store(true);
        if(timer.joinable())timer.join();
        for(auto& worker:workers)if(worker.joinable())worker.join();
    }
    ~Pool(){shutdown();}
};
}

extern "C" void* start392(void* addr,int stride,int count,int flags) {
    if(!addr||count<=0||count>32||stride!=4096*10240)return nullptr;
    try {
        return new direct392::Pool(addr,stride,count,flags);
    }catch(...){return nullptr;}
}
extern "C" unsigned long long stop392(void* ptr) {
    auto* pool=static_cast<direct392::Pool*>(ptr);
    if(!pool)return 0;
    auto n=pool->completed.load();
    delete pool;
    return n;
}
