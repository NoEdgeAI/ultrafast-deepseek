#!/usr/bin/env bash
# Parameterized Auxiliary TP2 CED Prefill Stage launcher (2x RTX 4090 48GB).
# Offloads post-Engram Layer 0..19 encoder tiles for >=224K cold prefill and
# long pre-image text prefixes, boosting 1M cold prefill to 18,300-18,670 TPS.
#
# Usage:
#   source env.generated
#   export ULTRAFAST_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1214
#   bash scripts/launch_aux.sh [tag] [extra partial14.py args...]

set -euo pipefail
umask 077

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -f "${REPO_ROOT}/env.generated" ]]; then
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/env.generated"
fi

WORK_ROOT="${ULTRAFAST_WORK_ROOT:-${HOME}/ultrafast-deepseek}"
export ULTRAFAST_VLLM_AUX="${ULTRAFAST_VLLM_AUX:-${WORK_ROOT}/vllm-aux-tp2}"
export ULTRAFAST_RUNTIME_DIR="${ULTRAFAST_RUNTIME_DIR:-${WORK_ROOT}/runtime}"
export ULTRAFAST_MODEL_DIR="${ULTRAFAST_MODEL_DIR:-}"
PYTHON_BIN="${ULTRAFAST_PYTHON:-python3}"

AUX_GPUS="${AUX_GPUS:-2,3}"
AUX_NUMA_NODE="${AUX_NUMA_NODE:-0}"
AUX_CPU_LIST="${AUX_CPU_LIST:-16-31,48-63}"
TAG="${1:-aux_r530}"
if [[ $# -gt 0 ]]; then shift; fi

if [[ ! "${TAG}" =~ ^[A-Za-z0-9_.-]+$ ]]; then
  echo "ERROR: Invalid stage tag '${TAG}'" >&2
  exit 2
fi
if [[ -z "${AUX_GPUS}" ]]; then
  echo "ERROR: AUX_GPUS is empty (8-GPU TP8-only mode). Set ENABLE_AUX_PREFILL=0." >&2
  exit 1
fi
if [[ -z "${ULTRAFAST_MODEL_DIR}" || ! -d "${ULTRAFAST_MODEL_DIR}" ]]; then
  echo "ERROR: Set ULTRAFAST_MODEL_DIR to your local DeepSeek-V4.1-Flash-1214 directory." >&2
  exit 1
fi
if [[ ! -d "${ULTRAFAST_VLLM_AUX}/vllm" ]]; then
  echo "ERROR: ULTRAFAST_VLLM_AUX (${ULTRAFAST_VLLM_AUX}) is missing vllm/. Run scripts/setup_env.sh first." >&2
  exit 1
fi

# Verify free VRAM on both auxiliary GPUs (unless SKIP_PREFLIGHT=1)
if [[ "${SKIP_PREFLIGHT:-0}" -ne 1 ]] && command -v nvidia-smi >/dev/null 2>&1; then
  FREE_OK=$(nvidia-smi -i "${AUX_GPUS}" --query-gpu=memory.free --format=csv,noheader,nounits \
    | awk '$1 > 40000 { n++ } END { print n + 0 }')
  if [[ "${FREE_OK}" -lt 2 ]]; then
    echo "ERROR: Expected 2 auxiliary GPUs (${AUX_GPUS}) with >40 GiB free VRAM; found ${FREE_OK}." >&2
    exit 1
  fi
fi

mkdir -p "${ULTRAFAST_RUNTIME_DIR}/logs" "${ULTRAFAST_RUNTIME_DIR}/accelerator"

export CUDA_VISIBLE_DEVICES="${AUX_GPUS}"
export VLLM_HOST_IP="${VLLM_HOST_IP:-127.0.0.1}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1
export FLASHINFER_DSV41_PAIRED_SWA=1
export VLLM_DSV41_INLINE_WOB_QUANT=1
export P102_MX89=1
export DS1214_FUSE_HC=1
export DS1214_FULL_TP=1
export MAX_JOBS="${MAX_JOBS:-8}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${ULTRAFAST_RUNTIME_DIR}/ext}"
export PYTHONPATH="${ULTRAFAST_VLLM_AUX}${PYTHONPATH:+:${PYTHONPATH}}"
export P102_TP2_LAB=YES
export P102_STAGE_INPUT=post_engram
export P102_STAGE_LOG="${ULTRAFAST_RUNTIME_DIR}/logs/${TAG}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-pinned_max_cached_size_mb:256,pinned_max_round_threshold_mb:256}"
unset VLLM_CUTLASS_SRC_DIR VLLM_FLASH_ATTN_SRC_DIR

if [[ "${P102_PAIR:-0}" == "1" ]]; then
  export P102_PAIR_ID="${P102_PAIR_ID:-$(cat /proc/sys/kernel/random/uuid 2>/dev/null || "${PYTHON_BIN}" -c 'import uuid; print(uuid.uuid4())')}"
  export P102_PAIR_CHUNK="${P102_PAIR_CHUNK:-4194304}"
fi

PARTIAL_SCRIPT="${ULTRAFAST_RUNTIME_DIR}/engine/roadmap/partial14.py"
if [[ ! -f "${PARTIAL_SCRIPT}" ]]; then
  PARTIAL_SCRIPT="${REPO_ROOT}/overlay/aux_tp2/runtime/partial14.py"
fi

cd "${ULTRAFAST_RUNTIME_DIR}"

if command -v numactl >/dev/null 2>&1 && [[ "${ENABLE_NUMA_BIND:-1}" -eq 1 ]]; then
  exec numactl --membind="${AUX_NUMA_NODE}" --physcpubind="${AUX_CPU_LIST}" \
    "${PYTHON_BIN}" -u "${PARTIAL_SCRIPT}" --model "${ULTRAFAST_MODEL_DIR}" "$@"
else
  exec "${PYTHON_BIN}" -u "${PARTIAL_SCRIPT}" --model "${ULTRAFAST_MODEL_DIR}" "$@"
fi
