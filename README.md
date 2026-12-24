# ultrafast-deepseek

**Lossless 500+ TPS Single-Stream Decode & 18,300+ TPS (up to 18,670 TPS, <55s) 1M-Token Cold Prefill for DeepSeek-V4.1-Flash on Commodity Non-P2P 10× RTX 4090 48GB**

[English](README.md) | [中文说明](README_CN.md) | [Agent Reproduction Protocol](AGENTS.md)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0%20(MIT%20No%20Claude)-blue.svg)](LICENSE)

---

## Headline Verified Performance (`R530` Frozen Stack)

All numbers below are strictly **`batch=1` single-stream**, **native MXFP4/MXFP8 weights**, **full 129,280-token vocabulary exact rejection sampling**, **`temperature = 1.0`** (matching DeepSeek official thinking-mode spec), **no NVLink**, **no P2P driver patch**, and **256 MiB BAR1** on **10× RTX 4090 48GB (8 Main TP8 + 2 Auxiliary TP2)**.

| Workload (`Max 100` Thinking Mode, `T=1.0`) | `ultrafast-deepseek` (`10× 4090 48GB`) | Official DeepSeek API (`deepseek-flash`) | Notes |
| :--- | :---: | :---: | :--- |
| **43-Task Paired Coding Suite** (fixed + multi-turn tools + long-history + cross-file) | **498 – 505 TPS** (42–43/43 pass) | 262 – 264 TPS | **1.90× – 2.06×** official speed; zero lossy shortcuts |
| **Real-World 90-Request Agentic Coding Session** (66.8K output tokens) | **567 TPS** overall (**616.7 TPS** sustained / **717 TPS** patch window) | ~250 – 310 TPS | Thinking: 486.6 TPS; code/tool output: 536.2 TPS |
| **Structured JSON Generation** | **693 – 737 TPS** | 382 TPS | 100% schema pass |
| **1M-Token Cold Prefill** (`1,000,427` tokens, **0% KV cache hit**) | **18,300 – 18,670 TPS** (**53.6 – 54.9 s** TTFT) | ~5.3 s (cluster) | **< 55 s** on 10× 4090; 100% pass on 38-assertion 1M coding eval |
| **1M-Token Warm Continuation** (`1,000,320` cached tokens) | **1.31 – 1.43 s** TTFT | ~2.6 s | Exact prefix cache reuse |
| **224K – 845K Long-History Tool Continuation** | **0.45 – 0.97 s** TTFT | — | Zero cache-seam misses after 224K boundary fix |
| **Short Multi-Turn File-Read Continuation** | **0.20 s** TTFT | — | Down from 0.80 s |
| **Multimodal + Tool Stress Test** (up to **384 images / 693 tool records**) | **488 – 513 TPS** decode, 0 OOM / 0 Xid | — | 384K + 4-image cold prefill cut `33.0 s → 25.2 s` (+25%) |

> **Honest Boundary Disclosure**: On high-entropy real-world Max reasoning requests with very low code predictability (~2.70 tokens/step acceptance at `T=1.0`), pure thinking decode averages **~395 – 413 TPS** (`6.55 ms/step`), because native 3-layer DSpark top-1 acceptance at `T=1.0` saturates near ~71%. See [`docs/WHAT_DID_NOT_WORK.md`](docs/WHAT_DID_NOT_WORK.md) for the full 4.1M-token on-policy distillation study proving this ceiling.

---

## System Architecture (`8 + 2` Heterogeneous Non-P2P Stack)

```mermaid
flowchart LR
    Client["Client (OpenAI Chat / Responses API)"] --> MW["ImageWire & Effort Router (off/low/high/max)"]
    MW --> Main["Main TP8 Engine (8x RTX 4090 48GB)\nHost-SHM AVX2 AllReduce + L2 Prefetch\nSM89 MXFP4/MXFP8 + 13-bit LM Head\nDSpark 7-tok Adaptive Block Verification"]
    Main <-->|"Engram 189 GiB CPU Offload\n(NUMA-pinned DDR4/DDR5)"| HostRAM["Host RAM (512 GiB+)"]
    Main <-->|"CED Layer-20 Tile Handoff\n(>=224K Cold Prefill + Pre-Image Text)"| Aux["Auxiliary TP2 Prefill Stage (2x RTX 4090 48GB)\nPost-Engram Dual-Side Prefill Tiles\n8-head/32-head Specialized Sparse Attn"]
```

### Eight Core Optimization Pillars

1. **Host-SHM Non-P2P AVX2 Two-Shot AllReduce + L2 Weight Prefetch Overlap** (`kernels/src/engine/`, `r11/heat/`, `r11/img19/latency22/`): Replaces NCCL over `NCCL_P2P_DISABLE=1` with pinned host-memory streaming DMA + fixed-order FP32 CPU AVX2 reduction, and fills all 79–87 PCIe AllReduce wait windows per step with explicit L2 prefetch of dense projections, router weights, and online-predicted top MoE experts (`-0.85 ms/step`).
2. **Online Per-Layer Decay MoE Expert Prefetch** (`vllm_sm80/distributed/p102_history18.py`, `p102_ahead26.py`, `p102_hints450/469.py`): Tracks per-request exponentially-decayed expert hit frequencies on GPU (zeroed on every new request) and pre-warms W1/W2 weights into L2 during AllReduce.
3. **Ada SM89 Custom MXFP4/MXFP8 & 8-Head Sparse Attention Kernels** (`kernels/src/engine/decode/`, `r11/attn/`, `r11/mat/`, `r11/img19/route418/`): Native compact MXFP8 `wo_a` projection (`-160 MiB/GPU` VRAM), short-batch split-K MXFP8 GEMMs (`libmx/libmx9`), 8-head TP8 mixed sparse attention (`libattn13`, `libmixed525`), fused mHC hyper-connections, and paired SWA (`FLASHINFER_DSV41_PAIRED_SWA=1`).
4. **Lossless 13-Bit Packed LM Head & Full-Vocab Fast Verifier** (`r11/vocab/`, `vllm/v1/worker/gpu/spec_decode/`): Exploits the invariant BF16 exponent range `[96, 127]` across all 661.9M vocabulary weights for bit-exact 13-bit packing (`-34 µs/call`), paired with 64-bit packed cross-GPU argmax/selection, fused DSpark Markov scoring (`libp102mark`), and exact full-129,280-vocab block rejection sampling.
5. **7-Token DSpark Adaptive Block Verification + All-Effort Support** (`p102_guide.py`, `p102_effort416.py`, `p102_admit50.py`): Dynamically selects verification widths `M ∈ {4, 5, 6, 8}` with CUDA Graph coverage across all thinking efforts (`off`, `low=50`, `high=75`, `max=100`) and tool-calling requests.
6. **`8 + 2` Heterogeneous Main(TP8) + Auxiliary(TP2) CED 1M Prefill Pipeline** (`overlay/aux_tp2/`, `vllm/p102_tiles528.py`): Exploits DeepSeek-V4.1-Flash's Layer-20 Causal Encoder-Decoder split—offloading post-Engram prefill chunks across both the 8 main GPUs (`~206 ms/chunk`) and 2 auxiliary GPUs (`~204 ms/chunk`) in lockstep, pushing 1M cold prefill from `~3,240 → 7,189 → 10,490 → 16,250 → 18,670 TPS` (`<55 s` TTFT) with 0 bit-exact diff.
7. **Prefix Cache Seam Fixes & Incremental Thinking Boundary Parser** (`p102_seam516.py`, `p102_short463.py`, `p102_parser421.py`): Eliminates 224K boundary cache misses (`7.58 s → 0.60 s`), aligns short-session cache thresholds (`0.80 s → 0.20 s`), and replaces $O(N)$ reverse-scan thinking boundary checks (`1.92 ms → 5 µs` at 32K thinking).
8. **NUMA Pinning, Page-Cache Governance & Pinned-Memory Caps** (`scripts/detect_topology.py`, `launch_main.sh`): Prevents dual-socket NUMA thrashing and 74-second driver lock stalls under heavy 384-image multimodal loads via `PYTORCH_ALLOC_CONF=pinned_max_cached_size_mb:256`, `NUMPY_MADVISE_HUGEPAGE=0`, and explicit `--numa-bind`.

---

## Repository Structure

```text
ultrafast-deepseek/
├── LICENSE                         # MITNC-1.0 (MIT + NO CLAUDE License)
├── README.md / README_CN.md        # English & Chinese documentation
├── AGENTS.md                       # AI Agent step-by-step reproduction & adaptation protocol
├── docs/
│   ├── ARCHITECTURE.md             # Deep dive into all 8 optimization pillars
│   ├── METHODOLOGY.md              # Full R1 → R530 engineering progression & delta table
│   ├── BENCHMARKS.md               # Verified decode, 1M prefill, and multimodal results
│   └── WHAT_DID_NOT_WORK.md        # Graveyard of disproven ideas (saves 40+ GPU hours)
├── patches/
│   ├── vllm-main-tp8-r530.patch    # Unified diff (59 files) over upstream vllm-deepseek-v4-sm89
│   └── vllm-aux-tp2-tiles528.patch # Unified diff (30 files) for 2-GPU auxiliary prefill stage
├── overlay/
│   ├── main_tp8/                   # Sanitized custom Python runtime modules for 8-GPU TP8
│   └── aux_tp2/                    # Sanitized 2-GPU TP2 auxiliary prefill runtime & controllers
├── kernels/
│   ├── build_kernels.py            # Unified source-only CUDA/C++ builder (--arch sm_89)
│   └── src/                        # Complete CUDA (.cu/.cuh) & C++ (.cpp/.h/.inc) sources
├── configs/
│   ├── r530_modes.json             # Active R530 runtime feature switches
│   ├── gpu-plan.json               # Decode wave & SM scheduling tables
│   ├── bus7.json / pipe8.json      # Non-P2P Host-SHM bus & pipeline schedules
│   ├── request-mode.json           # Adaptive verification & fast-path policy
│   └── visual21_tiles.json         # Vision tile packing configuration
├── scripts/
│   ├── detect_topology.py          # Auto-detect PCIe width, NUMA nodes, BAR1, optimal 8+2 GPU split
│   ├── setup_env.sh                # Environment, upstream vLLM, and kernel build bootstrapper
│   ├── apply_overlay.py            # Applies patches, overlays, configs, and compiled kernels
│   ├── launch_main.sh              # Parameterized 8-GPU TP8 server launcher (zero private paths)
│   ├── launch_aux.sh               # Parameterized 2-GPU TP2 auxiliary prefill launcher
│   ├── service.sh                  # Unified start/stop/status/restart supervisor
│   └── check_stack.py              # Read-only health, VRAM, NUMA, and peer status verifier
└── benchmarks/
    ├── prompts.py                  # 100% synthetic coding & 1M-token benchmark generators
    ├── verify_stack.py             # End-to-end smoke, effort routing, tool, and cache audit
    ├── bench_decode.py             # Single-stream Max/High coding decode bench (engine + stream TPS)
    └── bench_prefill_1m.py         # 1M-token cold (0% KV hit) & warm continuation prefill bench
```

---

## Quick Start

### Hardware & Software Prerequisites
- **Recommended Hardware**: 10× RTX 4090 48GB (8 Main TP8 + 2 Aux TP2) or 8× RTX 4090 48GB (TP8 only — achieves the same 500+ TPS decode; 1M cold prefill runs on 8 GPUs at ~10–12K TPS without the 2 aux GPUs), `>= 512 GiB` Host RAM (for 189 GiB CPU-offloaded Engram tables + shared-memory AllReduce).
- **Software Stack**: Linux x86_64, CUDA `12.9+`, Python `3.12`, PyTorch `2.13.0+cu129`, Triton `3.7+`, FlashInfer (`dsv41` SM89 build), upstream vLLM base [`yhfgyyf/vllm-deepseek-v4-sm89`](https://github.com/yhfgyyf/vllm-deepseek-v4-sm89) (`v0.28.1rc1+sm89cu129`).
- **Model Weights**: Official `deepseek-ai/DeepSeek-V4.1-Flash-1214` (48 safetensors shards, native MXFP4/MXFP8). No private calibrated weights are required—the stack runs out-of-the-box on native unmodified weights and DSpark draft heads.

### 5-Step Deployment

```bash
# 1. Detect GPU PCIe widths, NUMA topology, and generate optimal 8+2 assignment
python3 scripts/detect_topology.py --write-env env.generated
source env.generated

# 2. Bootstrap upstream vLLM base, apply R530 patches & overlays, and compile custom CUDA kernels
export ULTRAFAST_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1214
bash scripts/setup_env.sh --arch sm_89

# 3. Start the 8+2 stack (Main TP8 + Auxiliary TP2 prefill stage)
bash scripts/service.sh start

# 4. Run functional, effort-routing, tool-calling, and prefix-cache verification
python3 benchmarks/verify_stack.py --base-url http://127.0.0.1:12140

# 5. Benchmark single-stream Coding Decode (500+ TPS) and 1M Cold Prefill (18,300+ TPS)
python3 benchmarks/bench_decode.py --base-url http://127.0.0.1:12140 --effort max
python3 benchmarks/bench_prefill_1m.py --base-url http://127.0.0.1:12140 --effort max
```

### Reproducing with an AI Coding Agent

Point your coding agent directly to [`AGENTS.md`](AGENTS.md):
> *"Read `AGENTS.md` and `docs/METHODOLOGY.md`, detect this machine's GPU/NUMA topology with `scripts/detect_topology.py`, build and verify the `ultrafast-deepseek` stack end-to-end, and report decode TPS and 1M cold prefill TPS."*

---

## License

This project is licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`)**. See [`LICENSE`](LICENSE) for the full text.

- Permissive MIT rights for individuals, universities, startups, and independent users worldwide.
- Express exclusion and reservation of rights against Anthropic, PBC and its affiliates/models/crawlers (`Section 2`).
- Note: Upstream vLLM patches apply to Apache-2.0 licensed vLLM files; original kernel sources, overlays, tooling, benchmarks, and documentation in this repository are © 2026 NoEdgeAI under `MITNC-1.0`.
