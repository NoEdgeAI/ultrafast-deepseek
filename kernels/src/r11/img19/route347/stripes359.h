// Assign physical host pages on both sockets. A rank on either socket
// writes the same address interval. Each CPU core reads only local pages.
struct Layout359 {
    int share;
    int period;
    int firstCores;

    Layout359(int tag, int cores) {
        int code = tag / 10;
        share = code % 10;
        period = 32768 << (tag % 10);
        firstCores = std::clamp((cores * share + 4) / 8, 1, cores - 1);
    }

    int cpu(int id) const {
        const bool second = id >= firstCores;
        const int local = id - (second ? firstCores : 0);
        return (second ? 64 : 0) + 4 * (local % 16) + 2 + local/16;
    }

    void compute(unsigned char* memory, int stride, int start, int length,
                 int id, int workers, int flags) const {
        const bool first = id < firstCores;
        const int core = first ? id : id - firstCores;
        const int width = first ? firstCores : workers-firstCores;
        const int delta = first ? 0 : period * share / 8;
        const int stop = first ? period * share / 8 : period;
        const int boundary = start + length;
        auto src = reinterpret_cast<const __m256i*>(memory);
        auto dst = reinterpret_cast<__m256i*>(memory + 8*stride);
        const int pitch = stride / 32;
        for (int pos=start/period*period; pos<boundary; pos+=period) {
            int lo = std::max(start, pos+delta)/64;
            int hi = std::min(boundary, pos+stop)/64;
            if (hi <= lo) continue;
            const int begin = 2*(lo + (hi-lo) * core / width);
            const int end = 2*(lo + (hi-lo) * (core+1) / width);
            for (int j=begin; j<end; j+=2) {
                if ((flags & 2) && j + 10 < end) {
                    for (int r=0; r<8; r++)
                        _mm_prefetch(reinterpret_cast<const char*>(src+r*pitch+j+10), _MM_HINT_T0);
                }
                auto a=accum(src+j,pitch);
                auto b=accum(src+j+1,pitch);
                if (flags & 1) {
                    _mm256_stream_si256(dst+j,a);
                    _mm256_stream_si256(dst+j+1,b);
                } else {
                    _mm256_store_si256(dst+j,a);
                    _mm256_store_si256(dst+j+1,b);
                }
            }
        }
        _mm_sfence();
    }
};
