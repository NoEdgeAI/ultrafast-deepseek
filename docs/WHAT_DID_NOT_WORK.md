# What Did NOT Work (Disproven Approaches Graveyard)

During the `Stage 0 → R530` optimization campaign on `10× RTX 4090 48GB`, dozens of intuitively attractive ideas were implemented, benchmarked rigorously, and **rejected**. This document records them with concrete measured numbers so engineers and AI coding agents do not waste GPU hours repeating dead ends.

---

## 1. Hardware, Topology & Driver Dead Ends

| Disproven Approach | Hypothesis | Measured Outcome | Why It Failed |
| :--- | :--- | :--- | :--- |
| **`llama.cpp` layer/tensor split** | Lightweight C++ runtime without Python overhead | Stuck at **35 – 76.8 TPS** | Lacks DSpark speculative block verification, FP8/MXFP4 Tensor Core packing, and custom Host-SHM AVX2 overlap. |
| **Consumer P2P without ReBAR (`BAR1 = 256 MiB`)** | Force CUDA P2P across PCIe switches | Hard crash (`CUDA error 217` / peer access unsupported) | Consumer 4090s with 256 MiB BAR1 cannot map full peer VRAM windows without unstable kernel driver hacks; `NCCL_P2P_DISABLE=1` + Host-SHM AVX2 is clean, safe, and deterministic. |
| **Symmetric `GPU 0..7` (`4 + 4` across NUMA0/NUMA1)** | Simpler sequential GPU indexing | **Slower** than `0,1,4,5,6,7,8,9` (`2 + 6`) | Even 4+4 split maximizes cross-socket UPI/xGMI cache-line bounces on every AllReduce and Engram lookup; concentrating 6 main ranks on NUMA1 cuts cross-socket traffic sharply. |
| **Leaving Torch/CUPTI Profiler Configured** | Keep profiling hooks warm for on-demand traces | **+250 – 270 µs/step permanent regression** | CUPTI injects persistent CUDA Graph launch interception overhead that remains active even when profiling is idle until the server process restarts. |
| **Unlimited PyTorch Pinned Host Memory Cache** | Default allocator caching speeds up H2D/D2H | **74-second driver lock stall** under 384-image multimodal load | Linux memory compaction + massive pinned slab fragmentation stalls CUDA driver ioctls. Fixed by `PYTORCH_ALLOC_CONF=pinned_max_cached_size_mb:256` and `NUMPY_MADVISE_HUGEPAGE=0`. |

---

## 2. CUDA Kernel & Communication Micro-Optimization Dead Ends

| Disproven Approach | Variants Tested | Measured Outcome | Why It Failed |
| :--- | :---: | :--- | :--- |
| **MXFP4 Expert Up/Down Projection Unpack Micro-Rewrites** | **41 kernel variants** | **Slower by `0.12 – 1.45 µs`** per call | Existing SM89 Marlin/short-batch MXFP4 unpack instructions are already fully latency-hidden behind GDDR6X memory fetch; changing register staging increased register pressure and hurt occupancy. |
| **PCIe Early-Send / Chunked AllReduce Overlap** | **4 kernels** (>2 trillion elements verified) | **Slower by `1.5 – 26 µs`** on realistic activation distributions | Splitting small `M ≤ 8` decode activations (`~64–128 KiB`) into sub-chunks increases PCIe DMA transaction overhead, atomic fence latency, and CPU cache-line false sharing far more than it hides. |
| **Lossy Low-Precision / BF16 Non-Deterministic AllReduce** | Multiple reduction schemes | Rejected (numerical drift + tiny gain) | Fixed-order FP32 AVX2 reduction on host CPU already runs in microseconds inside the PCIe DMA shadow; giving up determinism saved negligible wall time while risking spec-verify divergence. |

---

## 3. Speculative Decoding & Draft Model Dead Ends (Critical Finding!)

Many attempts were made to break past the `~395–415 TPS` ceiling on high-entropy Max reasoning (`~2.70 tok/step` acceptance at `T=1.0`). **Every lightweight and full-weight draft retraining attempt hit the fundamental Bayes entropy ceiling at `T=1.0`**:

| Disproven Draft Approach | Scope / Effort | Measured Result (`T=1.0`) | Verdict |
| :--- | :--- | :--- | :--- |
| **Lowering Sampling Temperature (`T=0.65` or `T=0.0`)** | Thinking mode decode | Higher nominal accept rate, **but severe infinite `<think>` repetition loops** | **STRICTLY REJECTED.** RL-trained DeepSeek reasoning models require `T=1.0, top_p=1.0` to maintain healthy reasoning diversity. |
| **N-gram / Suffix Tree Auxiliary Draft** | Pure text + coding | **+0.2%** net TPS | Too slow on novel reasoning tokens; redundant with DSpark on repetitive code blocks. |
| **Lightweight Residual Correctors / Prefix Attention / Markov Re-weighting** | **10+ architectures** | **+0.07% – +0.27%** raw accept (**net negative** after compute latency) | Adding even `150 µs/step` of extra draft head compute wipes out sub-1% acceptance gains on a `6.5 ms` step. |
| **HeadStart 6-Branch Auxiliary Speculation on Spare GPUs** | Offload 6 parallel draft branches to spare 4090s | **8.61 ms/step** (> main step time!) | Communication roundtrip + branch verification width exceeded the main TP8 step latency. |
| **Community Off-Policy Draft Checkpoints** (`LocalSpark v4`, `dspark-thinking-regen`, `dspark-delta`) | Evaluated on paired coding & Max reasoning | **-3.5% to -0.25%** vs native DSpark | Off-policy checkpoints trained on different prompts/models diverge from the exact `DeepSeek-V4.1-Flash-1214` target distribution at `T=1.0`. |
| **Full On-Policy Distillation of Native 3-Layer DSpark + 308 Experts** | **4.1M real on-policy Max tokens** generated by the exact target model, full 3-layer DSpark + 308 MoE expert fine-tuning | Top-1 acceptance moved by only **`+0.04 pp`** (`~71%`), end-to-end tool Max TPS `+0.27%` (within noise, with occasional spurious tool calls) | **Proves Bayes Saturation**: A 3-layer 14.2B draft model predicting a 60-layer target model at `T=1.0` on high-entropy chain-of-thought reasoning is already at its information-theoretic acceptance ceiling (~71% top-1). Further gains require hardware with lower step latency (NVLink / Blackwell FP4), not more draft fine-tuning. |

---

## 4. Summary Rule for Future Contributors

Before investing time on `10× RTX 4090 48GB`:
- **Do NOT** rewrite MXFP4 projection unpack loops, chunked PCIe AllReduce, or re-distill the 3-layer DSpark draft for `T=1.0`.
- **DO** focus future work on:
  1. Porting the stack to **NVLink** (`H20/H200/B200`) or **Blackwell FP4 (`sm_120`, RTX PRO 5000/6000)** where the `~2.6 ms/step` PCIe host-hop disappears,
  2. Multi-stream continuous batching (`batch = 2..16`) for aggregate cluster throughput, and
  3. Further multimodal preprocessing overlap for extreme multi-hundred-image requests.
