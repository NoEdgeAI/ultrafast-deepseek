#!/usr/bin/env bash
# Parameterized Main TP8 server launcher for ultrafast-deepseek (R530).
# Runs out-of-the-box on native unmodified DeepSeek-V4.1-Flash-1214 weights
# and native 3-layer DSpark draft weights (no private weights or paths).
#
# Usage:
#   source env.generated
#   export ULTRAFAST_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1214
#   bash scripts/launch_main.sh [extra vllm serve flags...]

set -euo pipefail
umask 077

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Load env.generated automatically if present
if [[ -f "${REPO_ROOT}/env.generated" ]]; then
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/env.generated"
fi

WORK_ROOT="${ULTRAFAST_WORK_ROOT:-${HOME}/ultrafast-deepseek}"
export ULTRAFAST_VLLM_MAIN="${ULTRAFAST_VLLM_MAIN:-${WORK_ROOT}/vllm-main-tp8}"
export ULTRAFAST_RUNTIME_DIR="${ULTRAFAST_RUNTIME_DIR:-${WORK_ROOT}/runtime}"
export ULTRAFAST_MODEL_DIR="${ULTRAFAST_MODEL_DIR:-}"
PYTHON_BIN="${ULTRAFAST_PYTHON:-python3}"

if [[ -z "${ULTRAFAST_MODEL_DIR}" || ! -d "${ULTRAFAST_MODEL_DIR}" ]]; then
  echo "ERROR: Set ULTRAFAST_MODEL_DIR to your local DeepSeek-V4.1-Flash-1214 checkpoint directory." >&2
  exit 1
fi
if [[ ! -d "${ULTRAFAST_VLLM_MAIN}/vllm" ]]; then
  echo "ERROR: ULTRAFAST_VLLM_MAIN (${ULTRAFAST_VLLM_MAIN}) does not contain vllm/. Run scripts/setup_env.sh first." >&2
  exit 1
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-12140}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-ds1214}"
MAIN_GPUS="${MAIN_GPUS:-0,1,4,5,6,7,8,9}"
NUMA_BIND_NODES="${NUMA_BIND_NODES:-0 0 1 1 1 1 1 1}"
NUMA_BIND_CPUS="${NUMA_BIND_CPUS:-0-15 32-47 64-71 72-79 80-87 88-95 96-103 104-111}"
KV_CACHE_MEMORY_BYTES="${KV_CACHE_MEMORY_BYTES:-1233125376}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.975}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"

# Ensure ephemeral local HMAC wire key exists for ImageWire middleware (never committed)
WIRE_KEY_PATH="${P102_WIRE_KEY:-${ULTRAFAST_RUNTIME_DIR}/wire.key}"
if [[ ! -f "${WIRE_KEY_PATH}" ]]; then
  mkdir -p "$(dirname "${WIRE_KEY_PATH}")"
  "${PYTHON_BIN}" -c "import secrets, pathlib; p=pathlib.Path('${WIRE_KEY_PATH}'); p.write_text(secrets.token_hex(32)+'\n'); p.chmod(0o600)"
fi

# --- GPU, NUMA & Memory Allocator Governance ---
export CUDA_VISIBLE_DEVICES="${MAIN_GPUS}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export DS1214_HOST_AR="${DS1214_HOST_AR:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMPY_MADVISE_HUGEPAGE=0
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-pinned_max_cached_size_mb:256,pinned_max_round_threshold_mb:256}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1
export MAX_JOBS="${MAX_JOBS:-12}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_HOST_IP="${VLLM_HOST_IP:-127.0.0.1}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${ULTRAFAST_RUNTIME_DIR}/ext}"
export PYTHONPATH="${ULTRAFAST_VLLM_MAIN}${PYTHONPATH:+:${PYTHONPATH}}"
unset VLLM_CUTLASS_SRC_DIR VLLM_FLASH_ATTN_SRC_DIR

# --- Core SM89 & FlashInfer Switches ---
export FLASHINFER_DSV41_PAIRED_SWA=1
export VLLM_DSV41_INLINE_WOB_QUANT=1
export DS1214_DRAFT_LOCAL_K=128
export DS1214_BULK=0
export DS1214_FULL_TP=1
export DS1214_LOCAL_GREEDY=1
export DS1214_FUSE_HC=1

# --- Native Unmodified DSpark Default (No Private Calibrated Draft Required) ---
unset P102_Q21_REGISTER P102_Q21_DIRECTORY P102_Q21_SOURCE P102_AFFINE23_SPEC
export P102_DRAFT_DEFAULT=native
export P102_DECODE_DEFAULT=fast

# --- R530 Optimization Feature Flags ---
RT="${ULTRAFAST_RUNTIME_DIR}"
export P102_LINK=1
export P102_MX89=1
export P102_MARKOV=1
export P102_DENSE_MARKOV=1
export P102_FAST_VERIFY=1
export P102_VERIFIER=1
export P102_PROJECTION=1
export P102_COMPACT=1
export P102_SLOT_MODE=1
export P102_NARROW_INDEX=1
export P102_SMALL_INDEX_POOL=1
export P102_TOKEN_CACHE=1
export P102_EDIT_CACHE=1
export P102_PARALLEL_TOKENIZE=1
export P102_EARLY_WKV=1
export P102_EARLY_MIX=1
export P102_R11_ALIGN=1
export P102_R11_SPLIT=1
export P102_HISTORY18=1
export P102_READ17=1
export P102_HC17=1
export P102_INLINE17=1
export P102_FINE17=0
export P102_LOOK16=1
export P102_VOCAB15=1
export P102_LIMIT15=1
export P102_WORD15=1
export P102_GATE15=1
export P102_MAT14=1
export P102_JOINT12=6
export P102_MIXED13=1
export P102_GATE25=packed
export P102_INDEX25=all
export P102_ATTENTION25=fast
export P102_EXTRA26=verified
export P102_WIDE27=wide2
export P102_TOPK27=decode
export P102_SWA27=all
export P102_SLOT28=triple
export P102_ROWS29=flat
export P102_LOADER29=trim
export P102_EMBED29=all
export P102_BUNDLE_SHORT30=one
export P102_SCREEN_ROWS40=controlled
export P102_COLUMN22=full
export P102_SCALE24=both
export P102_PREDICT24=crossover
export P102_NUMBER_IMAGES=1
export P102_VISION_TIERS=1

# --- Parameterized Runtime Policy & Planning Table Paths ---
export P102_STAGE_DIR="${RT}/accelerator"
export P102_DIAG_DIR="${RT}/diagnostics"
export P102_TILE_POLICY="${RT}/r3-policy"
export P102_PREFILL_POLICY="${RT}/ygate-policy"
export P102_WAVE_TABLE="${RT}/engine/decode/gpu-plan.json"
export P102_BUS_TABLE="${RT}/engine/decode/bus7.json"
export P102_PIPE_PLAN="${RT}/engine/decode/pipe8.json"
export P102_REQUEST_MODE="${RT}/r11/stage18/request-mode.json"
export P102_VISION_DIR="${RT}/r11/img19"
export P102_WIRE_KEY="${WIRE_KEY_PATH}"
export P102_VISUAL21_PLAN="${RT}/r11/img19/visual21_winner"
export P102_RASTER_PLAN="${RT}/r11/img19/raster3_winner"
export P102_TOOL_ORDINAL_PLAN="${RT}/r11/img19/tool_winner"
export P102_FINISH_PLAN="${RT}/r11/img19/finish_winner"
export P102_BIND_MEDIA="${RT}/r11/img19/bind_disabled"
export P102_LEAD_PLAN="${RT}/r11/img19/lead_winner"
export P102_KEEP_VISION_PLAN="${RT}/r11/img19/vision_hold"
export P102_PROPOSAL21="${RT}/r11/img19/qhead_winner"
export P102_IMAGE_ROWS="${RT}/r11/img19/pack_winner"
export P102_TURN_PLAN="${RT}/r11/img19/turn_winner"
export P102_MMBPE_PLAN="${RT}/r11/img19/mm_bpe"
export P102_REUSE19_PLAN="${RT}/r11/img19/reuse_winner"
export P102_MIXED19_PLAN="${RT}/r11/img19/modal_winner"
export P102_HISTORY19_PLAN="${RT}/r11/img19/history_winner"
export P102_LONG_TESTED="${RT}/r11/img19/fastlong"
export P102_EXTRA26_SELECT="${RT}/r11/img19/release25_pipe530/ahead"
export P102_RGB_LOOKUP="${RT}/r11/img19/release25_pipe530/rgb"
export P102_ORDER22_PLAN="${RT}/r11/img19/release25_pipe530/coordinates"
export P102_CROSSOVER24_CHOICE="${RT}/r11/img19/release25_pipe530/cross"
export P102_LOOKAHEAD24="${RT}/r11/img19/release25_pipe530/queue"
export P102_IMAGE_CED24="${RT}/r11/img19/release25_pipe530/visual"

# Read NUMA bind arrays safely
read -r -a NUMA_NODES_ARR <<< "${NUMA_BIND_NODES}"
read -r -a NUMA_CPUS_ARR <<< "${NUMA_BIND_CPUS}"

NUMA_ARGS=()
if [[ "${ENABLE_NUMA_BIND:-1}" -eq 1 && "${#NUMA_NODES_ARR[@]}" -eq 8 && "${#NUMA_CPUS_ARR[@]}" -eq 8 ]]; then
  NUMA_ARGS=(--numa-bind --numa-bind-nodes "${NUMA_NODES_ARR[@]}" --numa-bind-cpus "${NUMA_CPUS_ARR[@]}")
fi

# NOTE: --profiler-config is intentionally OMITTED to avoid permanent +250us/step CUPTI CUDA Graph overhead.
exec "${PYTHON_BIN}" -m vllm.entrypoints.openai.api_server \
  --model "${ULTRAFAST_MODEL_DIR}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --tensor-parallel-size 8 \
  --distributed-executor-backend mp \
  --disable-custom-all-reduce \
  --moe-backend auto \
  --kv-cache-dtype fp8 \
  --block-size 128 \
  "${NUMA_ARGS[@]}" \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1, 2, 3, 4, 5, 6, 7, 8, 16]}' \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --kv-cache-memory-bytes "${KV_CACHE_MEMORY_BYTES}" \
  --engram-config '{"cpu_offload":true}' \
  --load-format safetensors \
  --safetensors-load-strategy lazy \
  --middleware vllm.p102_image_wire.ImageWire \
  --enable-auto-tool-choice \
  --tool-call-parser deepseek_v41 \
  --override-generation-config '{"temperature":1.0}' \
  --tokenizer-mode deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --limit-mm-per-prompt '{"image":384}' \
  --mm-processor-cache-gb 6 \
  --mm-encoder-tp-mode weights \
  --skip-mm-profiling \
  --allowed-media-domains images.invalid \
  --enable-prefix-caching \
  --prefix-cache-retention-interval 8192 \
  --hf-overrides '{"ced_prefill":true}' \
  --default-chat-template-kwargs '{"enable_thinking":true}' \
  --speculative-config '{"method":"dspark","draft_tensor_parallel_size":8,"num_speculative_tokens":7,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":true}' \
  "$@"
