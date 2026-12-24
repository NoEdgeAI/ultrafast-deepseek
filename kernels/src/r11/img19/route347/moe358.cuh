// One static specialization for each recorded prefill tile. Sizes and
// accumulation boundaries follow the installed release's Marlin wrapper.
template<int M, int N, int Occupancy, int Stages>
int calculate358(const int4* x, const int4* w, int4* out, int4* tmp, const int4* scales,
                 const int* ids, const int* experts, const int* count, const float* scores,
                 int* locks, int m, int n, int k, int top, int sms, int smem,
                 cudaStream_t stream) {
    constexpr int threads = N;
    auto kernel = MARLIN_NAMESPACE_NAME::Marlin<
        vllm::kBFloat16.id(), vllm::kFE2M1f.id(), vllm::kBFloat16.id(), vllm::kFE8M0fnu.id(),
        threads, M/16, N/16, 4, false, Stages, 2, false>;
    int shared = Occupancy == 1 ? smem : smem/Occupancy - 1024;
    if (n%N || k%64 || shared < 1024) return -3;
    cudaError_t result = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared);
    if (result != cudaSuccess) return int(result);
    kernel<<<sms*Occupancy, threads, shared, stream>>>(
        x, w, out, tmp, nullptr, nullptr, scales, nullptr, nullptr, nullptr,
        ids, experts, count, scores, top, false, k/32, m, n, k, locks, false, false, true);
    return int(cudaPeekAtLastError());
}

extern "C" int METHOD358(
    const int4* x, const int4* w, int4* out, int4* tmp, const int4* scales,
    const int* ids, const int* experts, const int* count, const float* scores,
    int* locks, int m, int n, int k, int top, int tile, int sms, int smem, int variant, cudaStream_t stream) {
    if (!x || !w || !out || !tmp || !scales || !ids || !experts || !count || !scores || !locks)
        return -1;
    if (m < 1 || m > 4096*6 || (top != 1 && top != 6) || !sms || !smem) return -2;
    #define RUN358(M,N,O,S) calculate358<M,N,O,S>(x,w,out,tmp,scales,ids,experts,count,scores,locks,m,n,k,top,sms,smem,stream)
    if (variant == 0) {
        if (tile == 48) return RUN358(48,128,2,4);
        if (tile == 64 && n%256 == 0) return RUN358(64,256,1,4);
        if (tile == 64) return RUN358(64,128,1,4);
    }
    if (variant == 1) {
        if (tile == 48) return RUN358(48,128,2,3);
        if (tile == 64 && n%256 == 0) return RUN358(64,256,1,3);
        if (tile == 64) return RUN358(64,128,1,3);
    }
    return -4;
    #undef RUN358
}
