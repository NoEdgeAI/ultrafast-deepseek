# Optimization Methodology (`Stage 0 → R530`)

This document is the step-by-step engineering playbook describing how **DeepSeek-V4.1-Flash (`ds1214`)** was accelerated on commodity non-P2P **10× RTX 4090 48GB** from **35 TPS → 500–616 TPS** single-stream decode and from **3,242 TPS → 18,670 TPS** 1M-token cold prefill — while preserving **100% lossless target distribution equivalence** (`T=1.0`, full 129,280-token vocabulary exact rejection sampling, native MXFP4/MXFP8 weights).

---

## 1. Optimization Progression Timeline

### A. Single-Stream Decode (`batch = 1`)

| Revision / Stage | Key Engineering Breakthrough | Step Latency (`ms/step`) | Decode TPS (`batch=1`) | Delta / Attribution |
| :--- | :--- | :---: | :---: | :--- |
| **Stage 0** | `llama.cpp` layer/tensor split baseline | ~28.6 | **35 → 76.8** | CPU/PCIe bottleneck, no DSpark |
| **Stage 7c** | Upstream `vllm-deepseek-v4-sm89` (SM89 MXFP4/FP8 + DSpark) | ~13.0 | **260.7** | Baseline vLLM + NCCL SHM |
| **Stage 7e** | Replace NCCL with Host-SHM deterministic AVX2 AllReduce (`libp102link.so`) | ~10.8 | **307.8** | **+47.1 TPS** (`-2.2 ms/step` PCIe AR) |
| **Stage 7j** | Full-TP dense/attention + fused mHC (`DS1214_FULL_TP=1`, `DS1214_FUSE_HC=1`) | ~9.4 | **356.0** | **+48.2 TPS** |
| **Stage 7q** | Short-batch SM89 MXFP8 (`libmx/libmx9`) + local greedy + adaptive verify | ~8.8 | **379** (non-think) / **~262** (High) | High/Max thinking still unoptimized |
| **R13** | 8-head TP8 mixed sparse attention (`libattn13.so`) | -0.33 ms | ~392 | Eliminated upper-half attention waste |
| **R14** | Native compact MXFP8 `wo_a` (`libmat14.so`) | -0.19 ms | ~400 | Also freed **160 MiB/GPU** VRAM |
| **R15** | **13-bit lossless LM Head** (`libh15.so`) + 64-bit packed argmax + `T=1.0` fix | -0.33 ms | ~412 | 0 ULP exact; fixed `T=0.65` loops |
| **R16** | **AllReduce wait-window L2 prefetch** (`libwarm16.so`, `libselect.so`) | **-0.66 ms** | ~442 | **+7.3%** single biggest micro-win |
| **R17** | Attention-phase `wo` prefetch + mHC register fusion (`libtouch17/libquick17`) | -0.20 ms | ~455 | Cleaner instruction scheduling |
| **R18** | **GPU online-decay MoE expert prefetch** (`librecent.so`) | **8.18–8.54 ms** | ~468 | Zero-leak per-request L2 warming |
| **R119 – R232** | Deep AllReduce-bus pipeline (`libcombo22`, `libwindow26`), router packing (`libgatepacked25`), scale/expert fold (`libattach24`, `libemit46`), CUPTI removal (`-270 µs`) | **6.8 – 7.4 ms** | **~509** (High) | Approached 4090 TP8 PCIe floor |
| **R416** | **Max 100 effort unlock** (`p102_effort416.py`, `p102_admit50.py`) + incremental parser (`p102_parser421.py`) | **6.5 – 7.2 ms** | **305 → 468–538** (Max) | Unlocked Max fast-path & tool-call speed |
| **R524 / R528 / R530** | Dual-side attention/read tiles (`libread522.so`, `libmixed525.so`), 224K seam fix (`p102_seam516.py`), short-continuation fix (`p102_short463.py`), Max text-tool routing (`R530`) | **6.55 – 8.2 ms** | **498–505** (43-task Max) / **567** (90-req real) / **616.7** peak / **737** JSON | **1.90× – 2.06×** official API speed |

---

### B. 1M-Token Cold Prefill (`1,000,427` tokens, 0% KV Cache Hit)

| Revision / Stage | Key Prefill Optimization | 1M Cold TTFT | 1M Cold Prefill TPS | Speedup vs Baseline |
| :--- | :--- | :---: | :---: | :---: |
| **M7** | Baseline full-layer 1M chunked prefill on 8× 4090 | 311.6 s | **3,242 TPS** | 1.00× |
| **L7** | Layer-20 CED split (`ced_prefill=true`) + 3,072-token replay | 165.3 s | **6,181 TPS** | 1.91× |
| **X7** | 2-segment microbatch overlap (`ygate-policy = 2g`) | 140.1 s | **7,189 TPS** | 2.22× |
| **R9 – R18** | DSA indexer & prefill kernel specialization (`libprefill25`, `libmatrix29`, `libwindow270`) | 97.0 s | **10,490 TPS** | 3.24× |
| **R344** | **`8 + 2` Main(TP8) + Aux(TP2) post-Engram CED pipeline** (`vstage12`, `libbulk339`, `libmixed328`) | 61.5 s | **16,253 TPS** | 5.01× |
| **R391 / R416** | Pair-synchronized DMA + guarded scoring (`libpair391`, `libscore389`, `librow380`) + page-cache governance | 54.6 s | **18,658 TPS** | 5.76× |
| **R528 / R530** | **Dual-side specialized 8-head/32-head sparse prefill MMA tiles** (`libmixed525.so`, `tiles528.mode=both`) + pre-image text offload | **53.6 – 54.9 s** | **18,300 – 18,670 TPS** | **5.76×** (Warm 1M: **1.34 s**) |

---

## 2. Reproducible Profiling & Engineering Loop

Every single optimization that survived into `R530` had to pass a strict 5-gate verification loop:

1. **Micro-Kernel Bit-Equivalence Proof**:
   - Standalone CUDA harness comparing new `.so` output against the deployed baseline across real recorded activations (`M ∈ {1..16}` decode, `tokens ∈ {33..4090}` prefill).
   - Requirement: **0 bit-diff** for deterministic reductions/packing (`libh15`, `libmixed525`, `libread522`), or exact FP32-accumulated parity within BF16 rounding tolerance.
2. **Step-Time Breakdown Without Persistent CUPTI**:
   - Measure step wall time via lightweight CUDA events (`libblade.so`) and Prometheus `request_decode_time_seconds` — never leave PyTorch/CUPTI profiler enabled on live servers (`+250 µs/step` permanent Graph overhead).
3. **End-to-End Functional & Anti-Loop Gate**:
   - Run paired coding tasks across `off / low / high / max` efforts + tool calling + multimodal inputs.
   - Reject any change that lowers pass rate, increases repetition loops (`>= 1,024` consecutive identical characters), or introduces NaN/Inf/Xid.
4. **Honest Cold-Cache Verification**:
   - For prefill benchmarks, pass a fresh `cache_salt` per trial and assert Prometheus `prefix_cache_hits_total` delta == `0` and `num_preemptions_total` delta == `0`.
5. **Rollback-Safe Feature Switches**:
   - Every major optimization is guarded by an explicit mode switch in `configs/r530_modes.json` (`$ULTRAFAST_RUNTIME_DIR/r11/img19/route80/*.mode`), allowing instant A/B toggling without recompiling or mutating model weights.

---

## 3. Where the Remaining Time Goes (Physical Bottleneck Analysis at `R530`)

At `R530`, a single 8-token verification step (`M=8`, 60 main layers + 3 draft layers) takes **~6.55 – 7.20 ms** on 8× non-P2P RTX 4090 48GB:

| Component | Share of `~6.8 ms` Step | Physical Bound |
| :--- | :---: | :--- |
| **Host-SHM PCIe AllReduce (79–87 roundtrips)** | ~2.6 ms (~38%) | PCIe Gen4 ×16 DMA roundtrip latency + host RAM hop (no NVLink/P2P) |
| **MoE Routed Experts (MXFP4 W4A16)** | ~2.0 ms (~29%) | GDDR6X bandwidth (`~1 TB/s/card`) + 8-expert read fanout |
| **Dense / Attention Projections + Sparse Attn** | ~1.3 ms (~19%) | SM89 Tensor Core + GDDR6X read |
| **3-Layer DSpark Draft + 13-bit LM Head + Verifier** | ~0.9 ms (~14%) | Draft step latency + 129K vocab projection |

### Key Takeaway for Scaling Beyond `R530`
- On non-P2P 4090s at `T=1.0`, **decode step latency (`~6.55 ms`) is physically pinned by PCIe Gen4 host-hop latency**, and **native 3-layer DSpark acceptance is physically pinned near its Bayes ceiling (~71% top-1 at `T=1.0`)**.
- Moving this exact codebase to **NVLink-equipped 8-GPU nodes** (disabling `DS1214_HOST_AR=1` and enabling native NVLink AllReduce) eliminates `~1.5–2.0 ms/step` immediately, pushing the same lossless stack to **650–850+ TPS** single-stream decode.
- Moving to **8× Blackwell RTX PRO 6000 96GB** (`sm_120`, 768 GB VRAM, 1.8 TB/s/card, native FP4 Tensor Cores, Engram resident in VRAM) lifts both single-stream speed and multi-stream concurrency substantially.
