#!/usr/bin/env bash
# Bootstrap upstream vllm-deepseek-v4-sm89, apply ultrafast-deepseek R530
# patches & overlays, compile custom CUDA/C++ kernels, and sync integrity hashes.
#
# Usage:
#   export ULTRAFAST_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1214
#   bash scripts/setup_env.sh --arch sm_89 [--skip-clone] [--core-only]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

CUDA_ARCH="${CUDA_ARCH:-sm_89}"
CPU_ARCH="${CPU_ARCH:-native}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 8)}"
UPSTREAM_REPO="${UPSTREAM_REPO:-https://github.com/yhfgyyf/vllm-deepseek-v4-sm89.git}"
UPSTREAM_REF="${UPSTREAM_REF:-}"
WORK_ROOT="${ULTRAFAST_WORK_ROOT:-${HOME}/ultrafast-deepseek}"
ULTRAFAST_VLLM_MAIN="${ULTRAFAST_VLLM_MAIN:-${WORK_ROOT}/vllm-main-tp8}"
ULTRAFAST_VLLM_AUX="${ULTRAFAST_VLLM_AUX:-${WORK_ROOT}/vllm-aux-tp2}"
ULTRAFAST_RUNTIME_DIR="${ULTRAFAST_RUNTIME_DIR:-${WORK_ROOT}/runtime}"
SKIP_CLONE=0
CORE_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch) CUDA_ARCH="$2"; shift 2 ;;
    --cpu-arch) CPU_ARCH="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --work-root)
      WORK_ROOT="$2"
      ULTRAFAST_VLLM_MAIN="${WORK_ROOT}/vllm-main-tp8"
      ULTRAFAST_VLLM_AUX="${WORK_ROOT}/vllm-aux-tp2"
      ULTRAFAST_RUNTIME_DIR="${WORK_ROOT}/runtime"
      shift 2
      ;;
    --upstream-ref) UPSTREAM_REF="$2"; shift 2 ;;
    --skip-clone) SKIP_CLONE=1; shift ;;
    --core-only) CORE_ONLY=1; shift ;;
    -h|--help)
      sed -n '2,10p' "$0"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

echo "=== ultrafast-deepseek Setup (R530) ==="
echo "  REPO_ROOT            : ${REPO_ROOT}"
echo "  CUDA_ARCH / CPU_ARCH : ${CUDA_ARCH} / ${CPU_ARCH}"
echo "  ULTRAFAST_VLLM_MAIN  : ${ULTRAFAST_VLLM_MAIN}"
echo "  ULTRAFAST_VLLM_AUX   : ${ULTRAFAST_VLLM_AUX}"
echo "  ULTRAFAST_RUNTIME_DIR: ${ULTRAFAST_RUNTIME_DIR}"

for tool in python3 git patch g++; do
  command -v "${tool}" >/dev/null 2>&1 || { echo "ERROR: required tool '${tool}' not found" >&2; exit 1; }
done
if ! command -v nvcc >/dev/null 2>&1 && [[ ! -x /usr/local/cuda/bin/nvcc ]]; then
  echo "ERROR: nvcc not found in PATH or /usr/local/cuda/bin/nvcc" >&2
  exit 1
fi

mkdir -p "${WORK_ROOT}" "${ULTRAFAST_RUNTIME_DIR}"

# 1. Clone upstream vllm-deepseek-v4-sm89 into Main and Aux trees
if [[ "${SKIP_CLONE}" -eq 0 ]]; then
  if [[ ! -d "${ULTRAFAST_VLLM_MAIN}/.git" ]]; then
    echo "[1/5] Cloning upstream ${UPSTREAM_REPO} -> ${ULTRAFAST_VLLM_MAIN}"
    git clone "${UPSTREAM_REPO}" "${ULTRAFAST_VLLM_MAIN}"
    if [[ -n "${UPSTREAM_REF}" ]]; then
      git -C "${ULTRAFAST_VLLM_MAIN}" checkout "${UPSTREAM_REF}"
    fi
  else
    echo "[1/5] Using existing Main vLLM tree: ${ULTRAFAST_VLLM_MAIN}"
  fi

  if [[ ! -d "${ULTRAFAST_VLLM_AUX}/.git" ]]; then
    echo "[2/5] Preparing Auxiliary TP2 vLLM tree -> ${ULTRAFAST_VLLM_AUX}"
    git clone --shared "${ULTRAFAST_VLLM_MAIN}" "${ULTRAFAST_VLLM_AUX}"
  else
    echo "[2/5] Using existing Auxiliary vLLM tree: ${ULTRAFAST_VLLM_AUX}"
  fi
else
  echo "[1-2/5] Skipping upstream clone (--skip-clone)"
fi

# 2. Apply R530 patches, overlays, mode switches, and policy configs
echo "[3/5] Applying R530 patches, Python overlays, and runtime configs..."
python3 "${REPO_ROOT}/scripts/apply_overlay.py" \
  --main-vllm "${ULTRAFAST_VLLM_MAIN}" \
  --aux-vllm "${ULTRAFAST_VLLM_AUX}" \
  --runtime-dir "${ULTRAFAST_RUNTIME_DIR}" \
  --no-sync-hashes

# 3. Compile custom CUDA/C++ kernels from source
echo "[4/5] Compiling custom kernels from source (arch=${CUDA_ARCH}, jobs=${JOBS})..."
BUILD_ARGS=(
  --arch "${CUDA_ARCH}"
  --cpu-arch "${CPU_ARCH}"
  --jobs "${JOBS}"
  --install-main "${ULTRAFAST_VLLM_MAIN}"
  --install-aux "${ULTRAFAST_VLLM_AUX}"
  --runtime-dir "${ULTRAFAST_RUNTIME_DIR}"
)
if [[ -d "${ULTRAFAST_VLLM_MAIN}/csrc" ]]; then
  BUILD_ARGS+=(--vllm-csrc "${ULTRAFAST_VLLM_MAIN}/csrc")
fi
if [[ "${CORE_ONLY}" -eq 1 ]]; then
  BUILD_ARGS+=(--core-only)
fi
python3 "${REPO_ROOT}/kernels/build_kernels.py" "${BUILD_ARGS[@]}"

# 4. Sync locally compiled .so SHA-256 digests into deployed overlay files
echo "[5/5] Synchronizing compiled .so integrity hashes into deployed overlays..."
python3 "${REPO_ROOT}/scripts/apply_overlay.py" \
  --main-vllm "${ULTRAFAST_VLLM_MAIN}" \
  --aux-vllm "${ULTRAFAST_VLLM_AUX}" \
  --runtime-dir "${ULTRAFAST_RUNTIME_DIR}" \
  --skip-patch \
  --build-manifest "${REPO_ROOT}/kernels/build/built_manifest.json"

cat <<EOF

=== Setup Complete ===
Export these variables (or add them to env.generated) before launching:
  export ULTRAFAST_VLLM_MAIN="${ULTRAFAST_VLLM_MAIN}"
  export ULTRAFAST_VLLM_AUX="${ULTRAFAST_VLLM_AUX}"
  export ULTRAFAST_RUNTIME_DIR="${ULTRAFAST_RUNTIME_DIR}"
  export ULTRAFAST_MODEL_DIR="\${ULTRAFAST_MODEL_DIR:-/path/to/DeepSeek-V4.1-Flash-1214}"

Next step:
  bash scripts/service.sh start
EOF
