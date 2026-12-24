// SPDX-License-Identifier: Apache-2.0
// Morrowmake/vllm-cmp170hx, dsv41-flash-recipe-1.0.2-plugin, vllm_sm80/distributed/host_shm_all_reduce.py. CUDA kernels isolated for benchmarking.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
namespace hostshm {

constexpr int MAX_BLOCKS = 32;
constexpr int MAX_RANKS = 8;
constexpr int64_t HEADER_BYTES = 256 * 1024;

// One flag per 128-byte line: four GPUs writing different words of one line
// through the root complex is the classic way to make a PCIe barrier slow.
struct alignas(128) Flag {
  uint32_t v;
  uint32_t pad[31];
};

struct Header {
  // [barrier][generation parity][block][rank].  Two barriers: the one-shot
  // path uses arrive[0] only, the two-shot path uses both.
  Flag arrive[2][2][MAX_BLOCKS][MAX_RANKS];  // 2*2*32*8*128 = 131072 B
  Flag err[MAX_RANKS];                       //         8*128 =   1024 B
};
static_assert(sizeof(Header) <= HEADER_BYTES, "header does not fit");

// Shared-segment layout, in units of slot_bytes after the header:
//
//   [2][NR]  scatter_p    generation-double-buffered, written by kernel stores
//   [2]      gather       generation-double-buffered, one shared buffer
//   [NR]     scatter_dma  NOT double-buffered, written by the copy engine
//
// `scatter_dma` needs no parity, which is what makes a capturable copy-engine
// publish possible at all: a graph node's address cannot depend on a counter
// living in device memory.  It is safe single-buffered because barrier 1 of the
// two-shot already proves every peer has finished reading our scatter slot -
// a peer releases arrive[1] only after its reduce, and its reduce is the only
// thing that reads us.  The gather buffer does need parity, because nothing
// orders a fast rank's next-generation gather write against a slow peer's
// current-generation gather read.  The one-shot has no second barrier, so it
// keeps using `scatter_p`.
__device__ __forceinline__ uint8_t* gather_base(uint8_t* base, int p, int nr,
                                                int64_t slot_bytes) {
  return base + HEADER_BYTES +
         (static_cast<int64_t>(2) * nr + p) * slot_bytes;
}

__device__ __forceinline__ uint8_t* scatter_dma_base(uint8_t* base, int nr,
                                                     int64_t slot_bytes) {
  return base + HEADER_BYTES + (static_cast<int64_t>(2) * nr + 2) * slot_bytes;
}

template <typename T, int N>
struct __align__(sizeof(T) * N) Vec {
  T d[N];
};

__device__ __forceinline__ float up(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float up(float x) { return x; }
__device__ __forceinline__ void down(float x, __nv_bfloat16* o) { *o = __float2bfloat16(x); }
__device__ __forceinline__ void down(float x, float* o) { *o = x; }

__device__ __forceinline__ void st_flag_release(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%1], %0;" ::"r"(v), "l"(p) : "memory");
}

__device__ __forceinline__ uint32_t ld_flag_acquire(uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

// Bounded block-scope barrier: publish `gen` for this block, then wait for the
// NR-1 peers.  Plain st.release.sys / ld.acquire.sys, never atomics - global
// atomics on this part collapse under contention.  Returns true if the wait hit
// its clock64() budget, in which case the caller must bail instead of hanging.
template <int NR>
__device__ __forceinline__ bool block_barrier(Flag* row, uint32_t gen, int rank,
                                              unsigned long long spin_cycles,
                                              int* aborted) {
  const int tid = threadIdx.x;
  if (tid == 0) *aborted = 0;
  __syncthreads();
  __threadfence_system();
  if (tid == 0) st_flag_release(&row[rank].v, gen);
  if (tid < NR && tid != rank) {
    uint32_t* f = &row[tid].v;
    const long long t0 = clock64();
    while (ld_flag_acquire(f) != gen) {
      if ((unsigned long long)(clock64() - t0) > spin_cycles) {
        *aborted = 1;
        break;
      }
#if __CUDA_ARCH__ >= 700
      __nanosleep(32);
#endif
    }
  }
  __syncthreads();
  return *aborted != 0;
}

// Never hang: flag the timeout, advance the counter so the next call is not
// stuck in the same generation, and leave `out` untouched so validation shouts.
__device__ __forceinline__ void bail(Header* h, uint32_t* seq, int b, int rank,
                                     uint32_t gen) {
  if (threadIdx.x == 0) {
    h->err[rank].v = gen | 0x80000000u;
    seq[b] = gen;
  }
}

// One-shot: publish own slot, barrier, reduce all slots in fixed rank order.
template <typename T, int N, int NR>
__global__ void __launch_bounds__(1024, 1)
oneshot(const Vec<T, N>* __restrict__ inp,
        Vec<T, N>* __restrict__ out,
        uint8_t* __restrict__ base,
        uint32_t* __restrict__ seq,
        int rank,
        int64_t nunits,
        int64_t slot_bytes,
        unsigned long long spin_cycles) {
  Header* h = reinterpret_cast<Header*>(base);
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;

  const uint32_t gen = seq[b] + 1u;
  const int p = static_cast<int>(gen & 1u);

  // Our own contribution is already in device memory, so phase 3 reads it from
  // `inp` instead of pulling our own slot back over PCIe: host reads per rank
  // drop from 4N to 3N.  Same values in the same fixed rank order, so the
  // result stays bitwise identical run-to-run and across ranks.
  uint8_t* const slots =
      base + HEADER_BYTES + static_cast<int64_t>(p) * NR * slot_bytes;
  Vec<T, N>* const mine =
      reinterpret_cast<Vec<T, N>*>(slots + static_cast<int64_t>(rank) * slot_bytes);
  const Vec<T, N>* src[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    src[r] = (r == rank)
                 ? inp
                 : reinterpret_cast<const Vec<T, N>*>(
                       slots + static_cast<int64_t>(r) * slot_bytes);
  }

  const int64_t per = (nunits + nb - 1) / nb;
  const int64_t lo = static_cast<int64_t>(b) * per;
  const int64_t hi = (lo + per) < nunits ? (lo + per) : nunits;

  // ---- phase 1: publish this block's stripe of our contribution ----------
  for (int64_t i = lo + tid; i < hi; i += nt) mine[i] = inp[i];
  __shared__ int aborted;

  // ---- phase 2: bounded wait for the peers' stripe ----------------------
  if (block_barrier<NR>(h->arrive[0][p][b], gen, rank, spin_cycles, &aborted)) {
    bail(h, seq, b, rank, gen);
    return;
  }

  // ---- phase 3: reduce in fixed rank order 0..NR-1, FP32 accumulate ------
  for (int64_t i = lo + tid; i < hi; i += nt) {
    float acc[N];
#pragma unroll
    for (int k = 0; k < N; ++k) acc[k] = 0.0f;
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      Vec<T, N> v = src[r][i];
#pragma unroll
      for (int k = 0; k < N; ++k) acc[k] += up(v.d[k]);
    }
    Vec<T, N> o;
#pragma unroll
    for (int k = 0; k < N; ++k) down(acc[k], &o.d[k]);
    out[i] = o;
  }

  if (tid == 0) seq[b] = gen;
}

// Two-shot: reduce-scatter into a shared gather buffer, then all-gather.
//
// Host bytes per rank fall from the one-shot's 4N (write N, read 3N) to 2.5N
// (write 3N/4 then N/4, read 3N/4 then 3N/4), at the cost of a second barrier.
// Block b owns stripe [lo, hi); within that stripe rank c owns sub-chunk c:
//   1. publish the stripe minus our own sub-chunk - the peers' sub-chunks are
//      the only part of it anybody ever reads from us;
//   2. barrier, then reduce our own sub-chunk from the NR-1 peer slots plus
//      `inp`, in fixed rank order, and publish that result once;
//   3. barrier, then copy the NR-1 peer-reduced sub-chunks into `out`.
// Sub-chunk c is summed by rank c alone and broadcast verbatim, so all ranks
// see bitwise identical bytes, and the accumulation order is still 0..NR-1.
template <typename T, int N, int NR>
__global__ void __launch_bounds__(1024, 1)
twoshot(const Vec<T, N>* __restrict__ inp,
        Vec<T, N>* __restrict__ out,
        uint8_t* __restrict__ base,
        uint32_t* __restrict__ seq,
        int rank,
        int64_t nunits,
        int64_t slot_bytes,
        unsigned long long spin_cycles) {
  Header* h = reinterpret_cast<Header*>(base);
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;

  const uint32_t gen = seq[b] + 1u;
  const int p = static_cast<int>(gen & 1u);

  uint8_t* const slots =
      base + HEADER_BYTES + static_cast<int64_t>(p) * NR * slot_bytes;
  Vec<T, N>* const mine =
      reinterpret_cast<Vec<T, N>*>(slots + static_cast<int64_t>(rank) * slot_bytes);
  // Each sub-chunk of the gather buffer is written only by its owner, so the NR
  // ranks write disjoint ranges of one shared buffer - no per-rank copies.
  Vec<T, N>* const gath = reinterpret_cast<Vec<T, N>*>(
      base + HEADER_BYTES + static_cast<int64_t>(2) * NR * slot_bytes +
      static_cast<int64_t>(p) * slot_bytes);
  const Vec<T, N>* src[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    src[r] = (r == rank)
                 ? inp
                 : reinterpret_cast<const Vec<T, N>*>(
                       slots + static_cast<int64_t>(r) * slot_bytes);
  }

  const int64_t per = (nunits + nb - 1) / nb;
  const int64_t lo = static_cast<int64_t>(b) * per;
  const int64_t hi = (lo + per) < nunits ? (lo + per) : nunits;
  const int64_t len = hi > lo ? hi - lo : 0;
  // A function of (nunits, nb, NR) only, so every rank agrees on the split.
  const int64_t m0 = lo + (len * static_cast<int64_t>(rank)) / NR;
  const int64_t m1 = lo + (len * static_cast<int64_t>(rank + 1)) / NR;

  __shared__ int aborted;

  // ---- 1: publish the peers' sub-chunks of our contribution --------------
  for (int64_t i = lo + tid; i < m0; i += nt) mine[i] = inp[i];
  for (int64_t i = m1 + tid; i < hi; i += nt) mine[i] = inp[i];
  if (block_barrier<NR>(h->arrive[0][p][b], gen, rank, spin_cycles, &aborted)) {
    bail(h, seq, b, rank, gen);
    return;
  }

  // ---- 2: reduce our sub-chunk, fixed rank order, FP32 accumulate --------
  for (int64_t i = m0 + tid; i < m1; i += nt) {
    float acc[N];
#pragma unroll
    for (int k = 0; k < N; ++k) acc[k] = 0.0f;
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      Vec<T, N> v = src[r][i];
#pragma unroll
      for (int k = 0; k < N; ++k) acc[k] += up(v.d[k]);
    }
    Vec<T, N> o;
#pragma unroll
    for (int k = 0; k < N; ++k) down(acc[k], &o.d[k]);
    gath[i] = o;
    out[i] = o;   // our own quarter of the result never goes back over PCIe
  }
  if (block_barrier<NR>(h->arrive[1][p][b], gen, rank, spin_cycles, &aborted)) {
    bail(h, seq, b, rank, gen);
    return;
  }

  // ---- 3: gather the peers' reduced sub-chunks ---------------------------
  for (int64_t i = lo + tid; i < m0; i += nt) out[i] = gath[i];
  for (int64_t i = m1 + tid; i < hi; i += nt) out[i] = gath[i];

  if (tid == 0) seq[b] = gen;
}

// Two-shot whose publish is done by the copy engine, not by kernel stores.
//
// Kernel stores into mapped host memory run at 4.01 GB/s, but a D2H
// cudaMemcpyAsync into the same cudaHostRegister'd pages runs at 6.70 GB/s with
// all four cards transferring at once - 1.67x, on the direction that is over
// half the candidate's cost.  The alternative considered
// was DMA on the *read* side, where zero-copy already matches the copy engine.
//
// So the launcher issues the two contiguous D2H copies of our contribution
// (the stripe minus our own sub-chunk) on the same stream, and this kernel
// starts at the barrier.  Stream ordering guarantees the copies have landed
// before the flag is released, and the kernel has no host stores outstanding at
// that point, so the release fence is cheap here - measurements showed a fence costs
// what it has to drain.
//
// Identical byte counts, accumulation order and owner-computed-and-broadcast
// structure as `twoshot`; only who performs the publish changes.
template <typename T, int N, int NR>
__global__ void __launch_bounds__(1024, 1)
twoshot_dma(const Vec<T, N>* __restrict__ inp,
            Vec<T, N>* __restrict__ out,
            uint8_t* __restrict__ base,
            uint32_t* __restrict__ seq,
            int rank,
            int64_t nunits,
            int64_t slot_bytes,
            unsigned long long spin_cycles) {
  Header* h = reinterpret_cast<Header*>(base);
  const int tid = threadIdx.x;
  const int nt = blockDim.x;

  const uint32_t gen = seq[0] + 1u;
  const int p = static_cast<int>(gen & 1u);

  uint8_t* const slots = scatter_dma_base(base, NR, slot_bytes);
  Vec<T, N>* const gath =
      reinterpret_cast<Vec<T, N>*>(gather_base(base, p, NR, slot_bytes));
  const Vec<T, N>* src[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    src[r] = (r == rank)
                 ? inp
                 : reinterpret_cast<const Vec<T, N>*>(
                       slots + static_cast<int64_t>(r) * slot_bytes);
  }

  const int64_t m0 = (nunits * static_cast<int64_t>(rank)) / NR;
  const int64_t m1 = (nunits * static_cast<int64_t>(rank + 1)) / NR;

  __shared__ int aborted;

  // ---- 1: the copy engine already published; just announce it ------------
  if (block_barrier<NR>(h->arrive[0][p][0], gen, rank, spin_cycles, &aborted)) {
    bail(h, seq, 0, rank, gen);
    return;
  }

  // ---- 2: reduce our sub-chunk, fixed rank order, FP32 accumulate --------
  for (int64_t i = m0 + tid; i < m1; i += nt) {
    float acc[N];
#pragma unroll
    for (int k = 0; k < N; ++k) acc[k] = 0.0f;
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      Vec<T, N> v = src[r][i];
#pragma unroll
      for (int k = 0; k < N; ++k) acc[k] += up(v.d[k]);
    }
    Vec<T, N> o;
#pragma unroll
    for (int k = 0; k < N; ++k) down(acc[k], &o.d[k]);
    gath[i] = o;
    out[i] = o;
  }
  if (block_barrier<NR>(h->arrive[1][p][0], gen, rank, spin_cycles, &aborted)) {
    bail(h, seq, 0, rank, gen);
    return;
  }

  // ---- 3: gather the peers' reduced sub-chunks ---------------------------
  for (int64_t i = tid; i < m0; i += nt) out[i] = gath[i];
  for (int64_t i = m1 + tid; i < nunits; i += nt) out[i] = gath[i];

  if (tid == 0) seq[0] = gen;
}

}  // namespace hostshm
