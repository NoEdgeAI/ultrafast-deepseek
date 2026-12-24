# AGENTS.md — Autonomous Reproduction & Hardware Adaptation Protocol

This file is written specifically for **AI coding agents** (e.g., Codex, Antigravity, Aider, Cursor) tasked with reproducing **500+ TPS single-stream decode** and **18,300+ TPS 1M-token cold prefill** for **DeepSeek-V4.1-Flash (`ds1214`)** on multi-GPU servers.

---

## 0. Hard Invariants (NEVER Violate)

1. **Strict Lossless Target Equivalence**:
   - Keep native MXFP4 routed experts + FP8 dense/attention weights (`DeepSeek-V4.1-Flash-1214`).
   - Keep full **129,280-token vocabulary** exact block rejection sampling (`rejection_sample_method="block"`).
   - Keep **`temperature = 1.0`, `top_p = 1.0`** in thinking mode. Do **not** lower temperature to chase fake TPS (low temperatures like `0.0–0.65` induce infinite `<think>` repetition loops on RL-trained reasoning models, and the fast-path admission gate `p102_admit50.py` strictly checks `temperature == 1.0, top_p == 1.0`).
   - Never shrink thinking effort (`max = 100`, `high = 75`, `low = 50`) or skip tool-call grammar validation to inflate throughput.
2. **Honest Measurement Rules (Anti-Cheat Gates)**:
   - Strictly **`batch = 1`** (`--max-num-seqs 1`) for single-stream decode benchmarks.
   - Always measure **BOTH** Prometheus engine decode TPS (`(output_tokens - 1) / request_decode_time_seconds`) AND client streaming TPS. Never report client-buffered burst readings alone.
   - Always verify **`prefix_cache_hits_total` delta == 0** and **`num_preemptions_total` delta == 0** (using a unique `cache_salt` per run) for **1M cold prefill**.
   - Detect repetition loops (`>= 1,024` consecutive identical characters in thinking/output): flag them as **FAIL** and include their elapsed time in effective TPS denominators.
   - Never enable Torch/CUPTI profiler on live benchmark runs (CUPTI leaves a permanent ~250 µs CUDA Graph launch regression per step even after profiling stops).
3. **Zero Private Artifacts**:
   - Never require private calibrated draft weights (`P102_Q21_REGISTER` is intentionally unset in `scripts/launch_main.sh`). Native unmodified DSpark weights achieve 500+ TPS coding decode and 18,300+ TPS 1M prefill out-of-the-box.

---

## 1. Exact Software Baseline

| Component | Verified Version |
| :--- | :--- |
| OS / Arch | Linux x86_64 (Ubuntu 22.04/24.04) |
| Python | `3.12.x` |
| CUDA Toolkit | `12.9` (or compatible `12.8–13.0` with SM89 support) |
| PyTorch | `2.13.0+cu129` |
| Triton | `3.7.1` |
| FlashInfer | `0.6.18` (DeepSeek-V4.1 SM89 build with paired SWA support) |
| Upstream vLLM Base | [`yhfgyyf/vllm-deepseek-v4-sm89`](https://github.com/yhfgyyf/vllm-deepseek-v4-sm89) (`v0.28.1rc1+sm89cu129`) |
| Model Checkpoint | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (48 safetensors shards, ~475 GiB) |

---

## 2. Deterministic Agent Reproduction Workflow

Execute these 7 steps in order. **Stop and fix** if any gate fails before proceeding to the next step.

### Step 1: Detect Hardware & PCIe/NUMA Topology
```bash
python3 scripts/detect_topology.py --write-env env.generated
cat env.generated
```
**Agent Decision Rules**:
- **10× 48GB GPUs (e.g., 10× RTX 4090 48GB)**: Assign **8 GPUs** to `MAIN_GPUS` (prioritizing PCIe ×16 links + single-NUMA density, e.g., `2 on NUMA0 + 6 on NUMA1`) and the remaining **2 PHB-paired GPUs** on NUMA0 to `AUX_GPUS`.
- **8× 48GB GPUs (no spare aux GPUs)**: Set `AUX_GPUS=""` and `ENABLE_AUX_PREFILL=0`. Main TP8 decode still hits **500+ TPS**; 1M cold prefill runs on TP8 alone (~10K–12K TPS).
- **Check Host RAM**: Must have `>= 300 GiB` available RAM (`512 GiB` total recommended) because DeepSeek-V4.1-Flash's 189 GiB FP8 Engram tables run with `--engram-config '{"cpu_offload":true}'`.
- **Check BAR1 / P2P**: If `BAR1 == 256 MiB` or P2P fails (`cudaErrorPeerAccessUnsupported`), keep `NCCL_P2P_DISABLE=1` and `DS1214_HOST_AR=1` (Host-SHM AVX2 AllReduce).

### Step 2: Build Upstream vLLM & Custom CUDA Kernels
```bash
source env.generated
export ULTRAFAST_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1214
export CUDA_ARCH=sm_89          # Change to sm_120 for Blackwell RTX PRO 5000/6000/5090
export CPU_ARCH=native          # Never hardcode znver2 on Intel/newer AMD CPUs

bash scripts/setup_env.sh --arch "$CUDA_ARCH"
```
If upstream `vllm-deepseek-v4-sm89` has drifted from `v0.28.1rc1+sm89cu129` and `git apply patches/vllm-main-tp8-r530.patch` has hunk conflicts:
1. Check out the exact `v0.28.1rc1` / commit closest to `86d35745` / `abd9d1ee`, OR
2. Apply the patch with `git apply --3way` / port each optimization pillar cleanly using `docs/ARCHITECTURE.md` and `docs/METHODOLOGY.md` as your blueprint.

### Step 3: Compile & Verify Custom Kernels
```bash
python3 kernels/build_kernels.py --arch "$CUDA_ARCH" --cpu-arch "$CPU_ARCH" --jobs "$(nproc)"
python3 scripts/apply_overlay.py --main-vllm "$ULTRAFAST_VLLM_MAIN" --aux-vllm "$ULTRAFAST_VLLM_AUX"
```
**Gate 3 (Pass Condition)**:
- Zero `nvcc` / `g++` build errors on core kernels.
- `python3 -m py_compile` passes with 0 errors across all applied overlay files.

### Step 4: Boot Main TP8 & Auxiliary TP2 Stack
```bash
bash scripts/service.sh start
python3 scripts/check_stack.py --base-url http://127.0.0.1:12140
```
**Gate 4 (Pass Condition)**:
- `/health` returns HTTP 200.
- `/v1/models` advertises `max_model_len == 1048576`.
- All 8 main GPUs show healthy VRAM headroom (`> 500 MiB` free after CUDA Graph capture, 0 allocator OOM retries).
- If `ENABLE_AUX_PREFILL=1`, auxiliary TP2 stage is online on `AUX_GPUS` with `mode=auto`.

### Step 5: Functional & Numerical Equivalence Audit
```bash
python3 benchmarks/verify_stack.py --base-url http://127.0.0.1:12140
```
**Gate 5 (Pass Condition)**:
- 100% pass across thinking efforts (`off`, `low`, `high`, `max`).
- Tool-calling roundtrip returns valid arguments with zero duplicate loops.
- Prefix cache isolation test passes (modifying the last page before a boundary invalidates the suffix cleanly; changing session/effort causes 0 cross-bleed).

### Step 6: Standardized Decode Benchmark (Target: 500+ TPS)
```bash
python3 benchmarks/bench_decode.py --base-url http://127.0.0.1:12140 --effort max --runs 2
```
**Gate 6 (Expected Targets on 8–10× RTX 4090 48GB)**:
- Fixed synthetic coding suite: **490 – 520 TPS** engine decode (`~6.6 – 7.0 ms/step`, `~3.4 – 3.6 tok/step`).
- Structured JSON tasks: **650 – 750 TPS**.
- Functional pass rate: **>= 95%** (zero repetition loops).

### Step 7: 1M-Token Cold Prefill & Warm Continuation Benchmark (Target: 18,300+ TPS)
```bash
python3 benchmarks/bench_prefill_1m.py --base-url http://127.0.0.1:12140 --effort max --trials 3
```
**Gate 7 (Expected Targets on 10× RTX 4090 48GB with 8+2 Aux Stage)**:
- `prefix_cache_hits` delta == `0` on every cold trial.
- Cold 1M prefill throughput: **18,300 – 18,700 TPS** (TTFT **< 55 s**).
- Warm 1M continuation (`~1,000,320` cached tokens): TTFT **< 1.6 s**.
- 0 CUDA errors, 0 Xids (`dmesg | grep NVRM`), 0 allocator OOM retries.

---

## 3. Adapting to Other Hardware (Agent Guidelines)

| Target Hardware | Key Differences vs `10× 4090 48GB` | Recommended Agent Changes |
| :--- | :--- | :--- |
| **8× RTX 4090 48GB** | No 2 spare aux GPUs | Set `ENABLE_AUX_PREFILL=0`; keep full TP8 decode stack (`500+ TPS` unchanged). |
| **8× RTX PRO 5000 72GB (Blackwell)** | Native FP4 Tensor Cores, 576 GB VRAM (fits Engram in VRAM!), PCIe 5.0 | Compile with `--arch sm_120`; disable `cpu_offload` for Engram if total VRAM fits; prefer native Blackwell FP4 Marlin/CUTLASS over Ada SM89 W4A16 dequant. |
| **4× / 8× RTX PRO 6000 96GB (Blackwell)** | Native FP4, 384/768 GB VRAM, 1.8 TB/s/GPU, PCIe 5.0 | Compile with `--arch sm_120`; on 8× cards, keep Engram in VRAM; on 4× cards, keep `--engram-config '{"cpu_offload":true}'` and TP4. |
| **8× H20-3e / H200 / B200 (NVLink)** | Real NVLink (`900–1800 GB/s`) + HBM3e (`32–64 TB/s`) | **Disable `DS1214_HOST_AR=1` and `NCCL_P2P_DISABLE=1`!** Use native NVLink Custom AllReduce / EP+DP Attention; keep DSpark adaptive block verification, 13-bit LM head, prefix cache fixes, and CED prefill. |

---

## 4. Known Dead Ends — Do NOT Waste Time Re-Testing

Before proposing further optimizations on `10× RTX 4090 48GB` (`T=1.0`, strict lossless), read [`docs/WHAT_DID_NOT_WORK.md`](docs/WHAT_DID_NOT_WORK.md). In brief, **all of the following have already been rigorously disproven**:
- **MXFP4 expert up/down projection register micro-rewrites** (41 variants tested: slower by `0.12–1.45 µs`).
- **PCIe early-send / chunked AllReduce overlap** (4 kernels, >2 trillion elements verified: slower by `1.5–26 µs` on normal distributions).
- **Lightweight residual draft correctors / prefix attention heads / Markov re-weighting / community off-policy DSpark drafts** (`-3.5%` to `+0.27%`, net negative after overhead).
- **Full 3-layer DSpark + 308-expert On-Policy distillation on 4.1M real Max tokens** (only `+0.04 pp` top-1 acceptance gain at `T=1.0`; native 3-layer DSpark is already at its Bayes ceiling for `T=1.0`).
- **Lowering temperature to `0.65` in thinking mode** (triggers severe multi-minute `<think>` repetition loops).
- **Re-enabling CUPTI/Torch profiler permanently** (adds `+250 µs/step` CUDA Graph launch latency forever until process restart).
