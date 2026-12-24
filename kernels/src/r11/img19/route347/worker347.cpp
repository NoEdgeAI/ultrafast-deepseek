#include "pipe347.h"

// Reuse the same fixed-rank AVX2 accumulator, including BF16 tie handling.
#define cpu_start original_start347
#define cpu_release original_release347
#include "../../../engine/engram/link.cpp"
#undef cpu_start
#undef cpu_release

namespace {
uint64_t read347(Cursor347& c) {
    return __atomic_load_n(&c.value, __ATOMIC_ACQUIRE);
}

void write347(Cursor347& c, uint64_t x) {
    __atomic_store_n(&c.value, x, __ATOMIC_RELEASE);
}

struct Workers {
    Progress347* flags;
    int stride, chunk, workers, workers0, policy;
    std::atomic<bool> quit{false};
    std::atomic<int> ready{0};
    std::vector<std::thread> pool;

    bool cancelled() {
        return quit.load(std::memory_order_relaxed) || read347(flags->fault);
    }

    void work(int id) {
        int node = id < workers0 ? 0 : 1;
        int ordinal = node == 0 ? id : id - workers0;
        int core = node * 64 + (ordinal % 16) * 4 + ((ordinal / 16 + 2) % 4);
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(core, &mask);
        if (pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask))
            write347(flags->fault, 1);
        ready.fetch_add(1);

        unsigned generation = 0;
        auto data = reinterpret_cast<unsigned char*>(flags) + header347;
        uint64_t last = __rdtsc();
        while (!cancelled()) {
            uint64_t desc = read347(flags->size[0]);
            if (uint32_t(desc >> 32) == generation) {
                uint64_t elapsed = __rdtsc() - last;
                if (elapsed < 65000000) _mm_pause();
                else if (elapsed < 800000000) usleep(60);
                else usleep(1600);
                continue;
            }
            ++generation;
            int amount = uint32_t(desc);
            if (uint32_t(desc >> 32) != generation || amount <= 0 ||
                amount > stride || amount % 64) {
                write347(flags->fault, 2);
                return;
            }
            for (int rank = 1; rank < 8; rank++) {
                while (read347(flags->size[rank]) != desc) {
                    if (cancelled()) return;
                    if (uint32_t(read347(flags->size[rank]) >> 32) == generation &&
                        read347(flags->size[rank]) != desc) {
                        write347(flags->fault, 3);
                        return;
                    }
                    _mm_pause();
                }
            }
            uint64_t start = uint64_t(generation) << 32;
            for (int offset = 0; offset < amount; offset += chunk) {
                int n = std::min(chunk, amount - offset);
                uint64_t target = start + offset + n;
                for (int i = 0; i < 8; i++) {
                    int rank = (id + i) % 8;
                    while (read347(flags->sent[rank]) < target) {
                        if (cancelled()) return;
                        _mm_pause();
                    }
                }
                sumrows(data + offset, stride, n, id, workers, policy);
                write347(flags->reduced[id], target);
            }
            last = __rdtsc();
        }
    }

    Workers(void* area, int step, int tile, int count, int first, int mode)
        : flags(static_cast<Progress347*>(area)), stride(step), chunk(tile),
          workers(count), workers0(first), policy(mode) {
        try {
            for (int id = 0; id < workers; id++)
                pool.emplace_back(&Workers::work, this, id);
        } catch (...) {
            finish();
            throw;
        }
        while (ready.load() < workers) usleep(50);
    }
    void finish() {
        quit.store(true);
        for (auto& t : pool) if (t.joinable()) t.join();
    }
    ~Workers() { finish(); }
};
}

extern "C" void* team347(void* area, int stride, int chunk, int workers, int workers0, int policy) {
    if (!area || uintptr_t(area) % 128 || stride <= 0 || stride % 128 ||
        workers < 1 || workers > 64 || workers0 < 0 || workers0 > workers ||
        chunk < 65536 || chunk % 64 || policy < 0 || policy > 3) return nullptr;
    try {
        auto p = new Workers(area, stride, chunk, workers, workers0, policy);
        if (read347(p->flags->fault)) {
            delete p;
            return nullptr;
        }
        return p;
    } catch (...) {
        return nullptr;
    }
}
extern "C" void stop347(void* team) {
    delete static_cast<Workers*>(team);
}
