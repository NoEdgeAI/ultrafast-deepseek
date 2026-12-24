# Verified Benchmarks (`ultrafast-deepseek` R530)

All measurements below were collected under strict **single-stream (`batch=1`, `--max-num-seqs 1`)**, **native unmodified DeepSeek-V4.1-Flash-1214 weights** (MXFP4 routed experts + FP8 dense/attention + 189 GiB CPU-offloaded Engram), **`temperature = 1.0`, `top_p = 1.0`**, full **129,280-token vocabulary** exact block rejection sampling, and **0 CUDA errors / 0 Xids / 0 allocator OOM retries**.

**Hardware**: Dual-socket server with **10× RTX 4090 48GB** (`8 Main TP8` on `0,1,4,5,6,7,8,9` + `2 Aux TP2` on `2,3`), PCIe Gen4, 256 MiB BAR1 (`NCCL_P2P_DISABLE=1`), 512 GiB Host DDR4/DDR5 RAM.

---

## 1. Single-Stream Decode Performance (`Max 100` Thinking Mode, `T=1.0`)

### A. 43-Task Paired Coding Suite (vs Official DeepSeek API)

Covers fixed algorithmic coding, multi-turn tool-calling workflows, long-history debugging, and cross-file repository patches, executed with identical prompts and automated unit-test grading.

| System | Aggregate Decode TPS | Pass Rate | Speedup vs Official |
| :--- | :---: | :---: | :---: |
| **Official `deepseek-flash` API** (`Max 100`) | 262 – 264 TPS | Baseline | 1.00× |
| **`ultrafast-deepseek` R528/R530 (10× 4090 48GB)** | **498 – 505 TPS** | **42–43 / 43** | **1.90× – 2.06×** |

### B. Real-World 90-Request Agentic Coding Session (`R530`, `Max 100`, 66,852 Output Tokens)

End-to-end production coding session lasting 6 min 14.67 s across 90 consecutive tool-calling requests (28 text-tool + 62 multimodal-tool requests, 30.95% thinking tokens + 69.05% code/patch/tool output):

| Metric | Measured Speed | Acceptance / Step Stats |
| :--- | :---: | :--- |
| **Overall Engine Decode TPS** | **567 TPS** | 52.27% draft accept, 4.64 tok/step, 8.17 ms/step |
| **Thinking Phase (`<think>`)** | **486.6 TPS** | Long thinking (`>=256 tok`): 461.4 TPS |
| **Actual Code / Tool Parameter Output** | **536.2 TPS** | Final reply prose: 473.3 TPS |
| **Longest Sustained Request (`34,761` output tokens, `49K` prompt, 90.75% cache hit)** | **616.7 TPS** | 61.70% draft accept, 5.32 tok/step, 8.62 ms/step, 1.23 s prefill |
| **Peak 20-Second Patch Generation Window** | **717 TPS** | 82.49% draft accept, 6.77 tok/step |
| **Remaining 89 Requests Average** | **521.7 TPS** | 44.37% draft accept, 4.08 tok/step, 7.79 ms/step |

### C. Workload Sensitivity & Honest Throughput Range

Draft acceptance rate scales directly with token predictability (8-gram repetition / code structure):

| Workload Category (`Max 100`, `T=1.0`, `batch=1`) | Typical Draft Accept | Tokens / Step | Measured Engine Decode TPS |
| :--- | :---: | :---: | :---: |
| **High-Entropy Deep Reasoning / Open-Ended Text Tools** | ~24 – 30% | ~2.7 – 3.0 | **390 – 415 TPS** (`6.55 ms/step`) |
| **General Agentic Coding & Cross-File Bug Fixes** | ~38 – 52% | ~3.6 – 4.6 | **495 – 567 TPS** |
| **Structured Code Patches & Boilerplate Edits** | ~60 – 82% | ~5.3 – 6.8 | **610 – 717 TPS** |
| **Strict Schema Structured JSON Generation** | ~65 – 75% | ~5.5 – 6.2 | **693 – 737 TPS** (vs 382 TPS official) |

---

## 2. Long-Context Prefill & Continuation Performance (Up to 1M Tokens)

Every cold prefill benchmark enforces a unique `cache_salt` and asserts Prometheus `prefix_cache_hits_total` delta == `0` and `num_preemptions_total` delta == `0`.

| Benchmark Scenario | Input Tokens | KV Cache Hit | TTFT (Seconds) | Prefill Throughput | Quality / Assertions |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1M Cold Prefill (`R528/R530`, 8+2 Dual-Side Tiles)** | `1,000,427` | **0%** (verified) | **53.6 – 54.9 s** | **18,300 – 18,670 TPS** | **38 / 38** 1M coding assertions pass |
| **1M Warm Continuation** | `1,000,427` | **99.99%** (`1,000,320`) | **1.31 – 1.43 s** | — | Exact prefix cache reuse |
| **845K Long-History Continuation** | `~845,000` | Warm prefix | **0.97 s** | — | 0 seam misses |
| **384K + 4-Image Multimodal Cold Prefill** | `~384,000` + 4 imgs | **0%** | **25.2 s** (was 33.0 s) | **~15,240 TPS** | **+25%** via pre-image CED offload |
| **224K Boundary Cache Seam Continuation** | `~224,000` | Warm prefix | **0.60 s** (was 7.58 s) | — | **12.6×** TTFT reduction |
| **Short Multi-Turn File-Read Continuation** | `~8K – 32K` | Warm prefix | **0.20 s** (was 0.80 s) | — | **4.0×** TTFT reduction |

---

## 3. Multimodal, Tool-Calling & Thinking-Parser Stress Tests

| Stress Test | Configuration | Measured Result |
| :--- | :--- | :--- |
| **Extreme Image + Tool Density** | **384 images + 693 tool records** in one context | **488 – 513 TPS** decode, 0 OOM, 0 Xid, 0 driver lock stalls |
| **32K Thinking Boundary Scan** | Incremental parser (`p102_parser421.py`) | **5 µs** per check (down from **1.92 ms**, **384×** faster) |
| **Effort Switching Isolation** | Rapid switching across `off / low / high / max` + tools + images (458 matrix checks) | **458 / 458** pass, 0 cache cross-bleed |
| **8-GPU TP8-Only Mode** (no 2 Aux GPUs) | `ENABLE_AUX_PREFILL=0` on 8× 4090 48GB | **500+ TPS** decode unchanged; 1M cold prefill ~10,490 TPS (~97 s) |

---

## 4. Reproducing These Numbers Locally

Use the included synthetic benchmark suite (zero private data required):

```bash
# 1. Functional, effort-routing, tool-calling & cache-isolation verification
python3 benchmarks/verify_stack.py --base-url http://127.0.0.1:12140

# 2. Single-stream Coding + JSON Decode benchmark (reports Prometheus engine TPS + stream TPS)
python3 benchmarks/bench_decode.py --base-url http://127.0.0.1:12140 --effort max --runs 2

# 3. 1M-Token Cold Prefill (asserts 0% KV hit) + Warm 1M Continuation benchmark
python3 benchmarks/bench_prefill_1m.py --base-url http://127.0.0.1:12140 --effort max --trials 3
```
