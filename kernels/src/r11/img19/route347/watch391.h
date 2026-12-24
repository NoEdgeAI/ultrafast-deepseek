// Stream memory waits have no device-side timeout. A failed peer must
// release the queue and cause the current request to be rejected before
// any of its cache rows can be sent back to the main worker.
#include <atomic>
#include <thread>
#include <chrono>
#include <cstdint>
#include <unistd.h>

struct Watch391 {
    using Clock=std::chrono::steady_clock;
    Header* page;
    Cell* error;
    int budget;
    std::atomic<bool> quit{false};
    std::thread worker;

    explicit Watch391(Header* memory,int limit=15000):page(memory),
      error(reinterpret_cast<Cell*>(memory+1)),budget(limit),worker(&Watch391::run,this) {}
    Watch391(const Watch391&)=delete;
    ~Watch391() {
        quit.store(true,std::memory_order_release);
        if(worker.joinable())worker.join();
    }
    static U get(Cell& c) {return __atomic_load_n(&c.value,__ATOMIC_ACQUIRE);}
    static void set(Cell& c,U n) {__atomic_store_n(&c.value,n,__ATOMIC_RELEASE);}
    bool failed() const {return get(*error)!=0;}
    void cancel() {
        set(*error,1);
        constexpr U sentinel=1ULL<<62;
        for(int r=0;r<2;r++) {
            set(page->ready[r],sentinel);
            set(page->done[r],sentinel);
        }
    }
    void run() {
        U last[4]={};
        auto since=Clock::now();
        while(!quit.load(std::memory_order_acquire)) {
            if(failed()) {
                cancel();
                usleep(200);
                continue;
            }
            U now[]={get(page->ready[0]),get(page->ready[1]),get(page->done[0]),get(page->done[1])};
            auto t=Clock::now();
            bool changed=false;
            for(int i=0;i<4;i++) {
                changed|=now[i]!=last[i];
                last[i]=now[i];
            }
            if(changed || (now[0]==now[1] && now[0]==now[2] && now[0]==now[3])) {
                since=t;
            } else if(t-since>std::chrono::milliseconds(budget)) {
                cancel();
            }
            usleep(20000);
        }
    }
};
