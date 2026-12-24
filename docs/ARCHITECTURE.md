# System Architecture (`ultrafast-deepseek` R530)

This document details the architecture of `ultrafast-deepseek`, a lossless inference acceleration stack for **DeepSeek-V4.1-Flash (`ds1214`)** running on commodity non-P2P **10× RTX 4090 48GB** hardware (with full compatibility for 8× RTX 4090 48GB in TP8-only mode).

> **Namespace Note**: Internal module names and environment variables retain the historical `p102_*` / `DS1214_*` prefixes used during the 530-revision engineering campaign so that upstream patches (`patches/vllm-main-tp8-r530.patch`, `patches/vllm-aux-tp2-tiles528.patch`) and custom CUDA entrypoints stay binary- and symbol-compatible without gratuitous renaming churn. All host-specific paths, IPs, credentials, and private data bindings have been parameterized or removed.

---

## 1. Hardware & Topology Design (`8 + 2` Heterogeneous Split)

DeepSeek-V4.1-Flash (`ds1214`) combines:
- **~286 GiB** GPU-resident weights (MXFP4 routed MoE experts + FP8 dense/attention + BF16 norms + 14.2B 3-layer DSpark draft model),
- **~189 GiB** FP8 **Engram** embedding tables offloaded to host RAM (`--engram-config '{"cpu_offload":true}'`),
- **Causal Encoder-Decoder (CED) split at Layer 20**, enabling a 1M-token context window with bounded KV cache memory (`--kv-cache-memory-bytes 1233125376` per GPU in FP8), and
- **Vision encoder + tool-calling + thinking modes** (`off`, `low=50`, `high=75`, `max=100`).

On a dual-socket 10× RTX 4090 48GB server without NVLink, with consumer PCIe BAR1 = 256 MiB (`NCCL_P2P_DISABLE=1`):

```mermaid
flowchart TB
    subgraph NUMA0["NUMA Node 0 (Host DDR + Engram Half 0)"]
        G0["GPU 0 (Main Rank 0, x16)"]
        G1["GPU 1 (Main Rank 1, x16)"]
        G2["GPU 2 (Aux Rank 0, PHB)"]
        G3["GPU 3 (Aux Rank 1, PHB)"]
    end
    subgraph NUMA1["NUMA Node 1 (Host DDR + Engram Half 1)"]
        G4["GPU 4 (Main Rank 2, x16)"]
        G5["GPU 5 (Main Rank 3, x16)"]
        G6["GPU 6 (Main Rank 4, x16)"]
        G7["GPU 7 (Main Rank 5, x16)"]
        G8["GPU 8 (Main Rank 6, x16)"]
        G9["GPU 9 (Main Rank 7, x16)"]
    end
    G0 & G1 & G4 & G5 & G6 & G7 & G8 & G9 <-->|"Host-SHM AVX2 AllReduce\n(8-way TP8 Decode + Prefill)"| SHM["Pinned Host Shared Memory\n(Deterministic FP32 Reduction)"]
    G0 & G1 & G4 & G5 & G6 & G7 & G8 & G9 <-->|"CED Layer-20 Tile Handoff\n(/dev/shm post-Engram IPC)"| G2 & G3
```

### Why `0,1,4,5,6,7,8,9` (Main TP8) + `2,3` (Aux TP2)?
- Placing 6 of the 8 main ranks on the same NUMA socket (`NUMA1`) instead of an even `4 + 4` split (`0..7`) minimizes cross-socket QPI/UPI/xGMI cache-line bouncing during Host-SHM AllReduce and Engram lookups.
- The 2 auxiliary GPUs (`2, 3`) sit on the same PCIe host bridge (`PHB`) on `NUMA0`, giving fast TP2 communication and isolated CPU cores (`numactl --membind=0 --physcpubind=16-31,48-63`) with zero interference against main-TP8 CUDA Graph decode workers.
- `scripts/detect_topology.py` automatically discovers PCIe link widths, PHB pairs, and NUMA affinity on any multi-GPU machine and generates `env.generated`.

---

## 2. The Eight Optimization Pillars

### Pillar 1: Non-P2P Host-SHM AVX2 AllReduce + L2 Prefetch Overlap
- **Problem**: On consumer RTX 4090s with 256 MiB BAR1 and `NCCL_P2P_DISABLE=1`, stock NCCL AllReduce over host memory adds **~1.5–2.2 ms/step** across the 79–87 AllReduces in every speculative decode verification step (60 main layers + 3 draft layers).
- **Solution** (`kernels/src/engine/balance/`, `kernels/src/engine/decode/wave.cu`, `libpipe8.so`, `libpacked_ar.so`, `libwarm16.so`, `libcombo22.so`, `libwindow26.so`, `vllm_sm80/distributed/p102link.py`):
  1. **Zero-copy Pinned Host-SHM Ring (`libp102link.so`)**: Each GPU writes its partial BF16 activation slice to pinned host shared memory via asynchronous DMA; pinned CPU worker threads perform **deterministic fixed-order FP32 AVX2+FMA reduction** (`-fno-fast-math -ffp-contract=off`) and broadcast back.
  2. **AllReduce Wait-Window L2 Prefetch (`libwarm16.so`, `libselect.so`, `libcombo22.so`)**: While a GPU waits for the PCIe round-trip (`~15–28 µs`), its streaming multiprocessors are otherwise 100% idle. Dedicated cooperative warp-prefetch blocks issue non-faulting L2 cacheline loads (`prefetch.global.L2`) for the next layer's dense projections, router weights, attention `wo` weights, and top predicted MoE experts.
  3. **Impact**: Cuts **-0.66 ms/step** from AllReduce wait-window prefetch alone (`+7.3%` end-to-end TPS), plus **~1.2 ms/step** vs stock NCCL SHM.

### Pillar 2: Online Per-Layer Exponential-Decay MoE Expert Prefetch
- **Problem**: In `batch=1` speculative verification (`M=4..8` tokens), MoE routed expert execution is purely memory-bandwidth bound on 4090 GDDR6X (`~1 TB/s`), and cold expert misses stall the Marlin/MXFP4 kernels.
- **Solution** (`vllm_sm80/distributed/p102_history18.py`, `p102_ahead26.py`, `p102_forecast83.py`, `librecent.so`, `libread450.so`, `libread469.so`):
  - Maintains a small GPU-resident exponentially decaying frequency histogram per MoE layer for the **active request** (reset cleanly on every new request ID — zero cross-request leakage).
  - During the preceding attention AllReduce window, pre-warms the W1/W2 weight tiles of the top-K predicted experts into the RTX 4090's massive **72 MiB L2 cache**.
  - Purely read-only L2 cache hints: **never alters routing scores, top-k indices, or numerical outputs**.

### Pillar 3: Ada SM89 Custom MXFP4/MXFP8 & 8-Head Sparse Attention Kernels
- **Problem**: Upstream kernels target Hopper (`sm_90`) or Blackwell (`sm_100/120`) and under-utilize Ada Lovelace (`sm_89`) registers, warp scheduling, and L2 capacity at `M ∈ [1, 16]`.
- **Solution**:
  - **Compact Native MXFP8 `wo_a` (`libmat14.so`, `r11/mat/material.cu`)**: Packs attention `wo_a` weights directly in compact MXFP8 format, saving **-0.19 ms/step** and **-160 MiB VRAM per GPU**.
  - **Short-Batch Split-K MXFP8 Linear (`libmx.so`, `libmx9.so`)**: Tuned SM89 warp-level BF16/FP8 MMA tiles for `M ≤ 16` verification batches.
  - **8-Head TP8 Mixed Sparse Attention (`libattn13.so`, `libmixed525.so`, `libread522.so`, `libsingle27.so`)**: Eliminates wasted upper-half MMA accumulators when `num_heads_per_rank == 8` (main TP8) while keeping specialized query register counts for `num_heads_per_rank == 32` (aux TP2). Paired with `FLASHINFER_DSV41_PAIRED_SWA=1`.
  - **Fused mHC Hyper-Connections & Direct Router (`DS1214_FUSE_HC=1`, `libquick17.so`, `libtouch17.so`, `libdirect.so`, `libgatepacked25.so`)**: Fuses residual mixing and MoE router gating into register-resident kernels.

### Pillar 4: Lossless 13-Bit Packed LM Head & 64-Bit Packed Cross-GPU Verifier
- **Problem**: Computing the full **129,280-vocabulary** LM head for `M=8` draft+bonus tokens (`[8, 129280]`) and performing exact distributed rejection sampling consumes `> 0.7 ms/step`.
- **Solution** (`r11/vocab/runtime.cu` -> `libh15.so`, `r11/win/choose.cu` -> `libpick14.so`, `engine/draft/mark.cu` -> `libp102mark.so`, `libfull.so`, `libcap.so`):
  - **Bit-Exact 13-Bit LM Head Packing (`P102_VOCAB15=1`)**: Every single one of DeepSeek-V4.1-Flash's 661.9M BF16 LM-head weights falls within the biased exponent range `[96, 127]` (only 5 exponent bits instead of 8, plus 1 sign bit + 7 mantissa bits = **13 bits**). Packing 13-bit weights cuts LM-head memory traffic by **18.75%** with **0 ULP difference** (`-34 µs` per LM head call, applied to both main and draft heads).
  - **64-Bit Packed Cross-GPU Argmax & Fast Block Verifier (`P102_FAST_VERIFY=1`, `P102_MARKOV=1`)**: Packs `(logit, token_id)` into single 64-bit reductions across the 8 TP ranks and runs exact full-vocab block rejection sampling on GPU without host roundtrips.

### Pillar 5: 7-Token DSpark Adaptive Block Verification & All-Effort Routing
- **Configuration**: `--speculative-config '{"method":"dspark","draft_tensor_parallel_size":8,"num_speculative_tokens":7,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":true}'`
- **Adaptive Admission & CUDA Graph Coverage** (`vllm/p102_admit50.py`, `p102_effort416.py`, `p102_guide.py`, `p102_capacity.py`):
  - Captures `FULL_AND_PIECEWISE` CUDA Graphs for `[1, 2, 3, 4, 5, 6, 7, 8, 16]`.
  - Dynamically picks speculative depth `M ∈ {4, 5, 6, 8}` based on live draft entropy/confidence (`libchoose12.so`, `libcap.so`).
  - Explicitly unlocks the fast verification & draft paths across **all thinking efforts** (`off`, `low=50`, `high=75`, `max=100`) and tool-calling requests, resolving an early bottleneck where `Max 100` fell back to unoptimized paths (`305 → 500+ TPS`).
  - Enforces strict admission checks (`temperature == 1.0, top_p == 1.0`) and automatically isolates prefix-cache salts per effort/tool/vision family so zero cross-mode cache corruption can occur.

### Pillar 6: `8 + 2` Heterogeneous CED 1M-Token Prefill Pipeline
- **Problem**: At `1,000,000` tokens cold prefill (0% KV cache hit), standard chunked prefill on 8× 4090 takes `~311 s` (`3,242 TPS`).
- **Architectural Breakthrough** (`overlay/aux_tp2/`, `vllm/p102_tiles528.py`, `vllm/models/deepseek_v4_1/nvidia/p102_interlink.py`, `p102_wire302.py`, `libmixed525.so`, `libbulk339.so`, `libpair391.so`, `libscore389.so`):
  1. **Layer-20 CED Split (`--hf-overrides '{"ced_prefill":true}'`)**: DeepSeek-V4.1-Flash's Causal Encoder-Decoder architecture only requires layers `0..19` to produce full encoder states for historical chunks before running the decoder layers on the tail (`--prefix-cache-retention-interval 8192`).
  2. **Post-Engram Dual-Side Dispatch (`P102_STAGE_INPUT=post_engram`, `stage530.mode = "224000 1271483"`)**:
     - For prompts `>= 224,000` tokens (and long pre-image text prefixes), Main TP8 runs Engram CPU lookup once, then splits post-Engram layer `0..19` chunks between **Main TP8 (8 GPUs, `~206 ms/chunk`)** and **Aux TP2 (2 GPUs, `~204 ms/chunk`)** via `/dev/shm/cache-encoder-<uid>-<key>` shared memory rings!
     - Aux TP2 skips Engram weights entirely (`".engram." not in name`) and runs only encoder layers `0..19` with 32-head specialized sparse attention tiles (`libmixed525.so`), keeping VRAM cleanly under 48 GiB on 2× 4090.
     - Main TP8 runs 8-head specialized sparse attention tiles (`libmixed525.so`) with trimmed MMA accumulators (`tiles528.mode = "both"`).
  3. **Exact Numerical Parity**: Every handoff is verified against single-engine execution (0 numerical drift across 1M-token 38-assertion coding evaluations).
  4. **Result**: 1M cold prefill drops from **311.6 s → 53.6 – 54.9 s (18,300 – 18,670 TPS)**!

### Pillar 7: Prefix Cache Seam Fixes, Incremental Thinking Parser & Vision Packing
- **224K Seam Boundary Fix (`p102_seam516.py`)**: Fixed a prefix-cache alignment seam around the 224K threshold that previously forced full chunk recomputation (`7.58 s → 0.60 s` TTFT on 224K+ continuations).
- **Short Continuation Threshold Alignment (`p102_short463.py`)**: Eliminated unnecessary re-prefill on short multi-turn file-read tool continuations (`0.80 s → 0.20 s` TTFT).
- **Incremental Thinking Boundary Parser (`p102_parser421.py`)**: Replaced $O(N)$ reverse-scan of accumulated reasoning tokens with an $O(1)$ incremental state machine (`1.92 ms → 5 µs` at 32K thinking tokens).
- **Multimodal Image Wire & Vision Tile Packing (`p102_image_wire.py`, `p102_lut21.py`, `configs/visual21_tiles.json`)**: Supports up to **384 images per prompt** (`--limit-mm-per-prompt '{"image":384}'`), parallel tokenization (`P102_PARALLEL_TOKENIZE=1`), and pre-image CED text offload (384K + 4-image cold prefill cut `33.0 s → 25.2 s`).

### Pillar 8: NUMA Pinning, Memory Allocator Caps & Page-Cache Governance
- **Pinned Memory Cap**: `PYTORCH_ALLOC_CONF=pinned_max_cached_size_mb:256,pinned_max_round_threshold_mb:256` + `NUMPY_MADVISE_HUGEPAGE=0` prevents the Linux kernel from accumulating massive pinned host buffers that triggered 74-second CUDA driver lock stalls during 384-image multimodal workloads.
- **Explicit NUMA Binding**: Main TP8 binds each rank's host threads and allocator pages to its physical GPU socket (`--numa-bind --numa-bind-nodes ... --numa-bind-cpus ...`), while Aux TP2 binds exclusively to its isolated NUMA0 cores via `numactl`.
- **CUPTI Hygiene**: Torch/CUPTI profiler is strictly **disabled** in production launch scripts because activating CUPTI leaves a permanent `+250 µs/step` CUDA Graph launch regression until process restart.

---

## 3. Memory Budget (Per 48 GiB RTX 4090)

| Component | Main TP8 (per GPU) | Aux TP2 (per GPU) |
| :--- | :---: | :---: |
| Model Weights (MXFP4 Experts + FP8 Dense/Attn + Draft) | ~35.8 GiB | ~34.5 GiB (Layers 0–19 only, no Engram/Draft) |
| FP8 KV Cache (`--kv-cache-memory-bytes 1233125376`) | ~1.15 GiB | Dynamic chunk workspace |
| CUDA Graph Pools (`[1..8, 16]`) + Activation Scratch | ~9.2 GiB | ~4.8 GiB |
| Free Safety Headroom | **~1.5 – 2.2 GiB** | **~8.5+ GiB** |
| Host RAM (Engram 189 GiB + SHM AllReduce + Aux IPC) | ~230 GiB total (512 GiB recommended) | Shared on host |
