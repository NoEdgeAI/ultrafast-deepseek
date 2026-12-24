#!/usr/bin/env bash
# Unified start/stop/restart/status/logs supervisor for ultrafast-deepseek
# (Main TP8 + optional Auxiliary TP2 CED Prefill Stage via tmux).
#
# Usage:
#   bash scripts/service.sh start
#   bash scripts/service.sh status
#   bash scripts/service.sh stop [--force]
#   bash scripts/service.sh restart
#   bash scripts/service.sh logs [main|aux]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -f "${REPO_ROOT}/env.generated" ]]; then
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/env.generated"
fi

MAIN_SESSION="${ULTRAFAST_MAIN_SESSION:-ultrafast-main}"
AUX_SESSION="${ULTRAFAST_AUX_SESSION:-ultrafast-aux}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-12140}"
BASE_URL="http://${HOST}:${PORT}"
ENABLE_AUX_PREFILL="${ENABLE_AUX_PREFILL:-1}"
WORK_ROOT="${ULTRAFAST_WORK_ROOT:-${HOME}/ultrafast-deepseek}"
ULTRAFAST_RUNTIME_DIR="${ULTRAFAST_RUNTIME_DIR:-${WORK_ROOT}/runtime}"
LOG_DIR="${ULTRAFAST_RUNTIME_DIR}/logs"

require_tmux() {
  command -v tmux >/dev/null 2>&1 || { echo "ERROR: tmux is required for scripts/service.sh" >&2; exit 1; }
}

session_exists() {
  tmux has-session -t "=$1" 2>/dev/null
}

wait_for_health() {
  local timeout="${1:-600}"
  local elapsed=0
  echo "Waiting for Main TP8 server at ${BASE_URL}/health (timeout ${timeout}s)..."
  while [[ "${elapsed}" -lt "${timeout}" ]]; do
    if curl -fsS --max-time 2 "${BASE_URL}/health" >/dev/null 2>&1; then
      echo "Main TP8 server is healthy (${elapsed}s)."
      return 0
    fi
    if ! session_exists "${MAIN_SESSION}"; then
      echo "ERROR: ${MAIN_SESSION} exited during startup. Check ${LOG_DIR}/main.log" >&2
      return 1
    fi
    sleep 3
    elapsed=$((elapsed + 3))
  done
  echo "ERROR: Timed out waiting for ${BASE_URL}/health after ${timeout}s." >&2
  return 1
}

check_idle_before_stop() {
  local force="$1"
  [[ "${force}" -eq 1 ]] && return 0
  if curl -fsS --max-time 2 "${BASE_URL}/metrics" 2>/dev/null \
    | awk '/^vllm:num_requests_(running|waiting)/ { sum += $NF } END { exit (sum > 0 ? 1 : 0) }'; then
    return 0
  fi
  echo "ERROR: Active requests detected on ${BASE_URL}. Re-run with --force to stop immediately." >&2
  return 1
}

do_start() {
  require_tmux
  mkdir -p "${LOG_DIR}"

  if session_exists "${MAIN_SESSION}"; then
    echo "Main TP8 session '${MAIN_SESSION}' is already running."
  else
    echo "Starting Main TP8 server in tmux session '${MAIN_SESSION}'..."
    tmux new-session -d -s "${MAIN_SESSION}" \
      "bash '${SCRIPT_DIR}/launch_main.sh' 2>&1 | tee -a '${LOG_DIR}/main.log'"
  fi

  if [[ "${ENABLE_AUX_PREFILL}" -eq 1 && -n "${AUX_GPUS:-}" ]]; then
    if session_exists "${AUX_SESSION}"; then
      echo "Auxiliary TP2 session '${AUX_SESSION}' is already running."
    else
      echo "Starting Auxiliary TP2 prefill stage in tmux session '${AUX_SESSION}'..."
      tmux new-session -d -s "${AUX_SESSION}" \
        "bash '${SCRIPT_DIR}/launch_aux.sh' aux_$(date +%Y%m%d_%H%M%S) 2>&1 | tee -a '${LOG_DIR}/aux.log'"
    fi
  else
    echo "Auxiliary TP2 prefill stage disabled (ENABLE_AUX_PREFILL=${ENABLE_AUX_PREFILL}, AUX_GPUS='${AUX_GPUS:-}')."
  fi

  if [[ "${WAIT_READY:-1}" -eq 1 ]]; then
    wait_for_health "${START_TIMEOUT:-900}"
    python3 "${SCRIPT_DIR}/check_stack.py" --base-url "${BASE_URL}" || true
  fi
}

do_stop() {
  local force="${1:-0}"
  require_tmux
  check_idle_before_stop "${force}"

  for sess in "${AUX_SESSION}" "${MAIN_SESSION}"; do
    if session_exists "${sess}"; then
      echo "Stopping tmux session '${sess}'..."
      tmux send-keys -t "=${sess}" C-c 2>/dev/null || true
    fi
  done

  sleep 3
  for sess in "${AUX_SESSION}" "${MAIN_SESSION}"; do
    if session_exists "${sess}"; then
      echo "Terminating remaining tmux session '${sess}'..."
      tmux kill-session -t "=${sess}" 2>/dev/null || true
    fi
  done

  echo "Stopped ultrafast-deepseek sessions."
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader
  fi
}

do_status() {
  echo "tmux sessions:"
  for sess in "${MAIN_SESSION}" "${AUX_SESSION}"; do
    if session_exists "${sess}"; then
      echo "  ${sess}: RUNNING"
    else
      echo "  ${sess}: STOPPED"
    fi
  done
  python3 "${SCRIPT_DIR}/check_stack.py" --base-url "${BASE_URL}" || true
}

do_logs() {
  local target="${1:-main}"
  case "${target}" in
    main) tail -n 80 -f "${LOG_DIR}/main.log" ;;
    aux)  tail -n 80 -f "${LOG_DIR}/aux.log" ;;
    *) echo "Usage: $0 logs [main|aux]" >&2; exit 2 ;;
  esac
}

CMD="${1:-status}"
shift || true

case "${CMD}" in
  start) do_start ;;
  stop)
    FORCE=0
    [[ "${1:-}" == "--force" ]] && FORCE=1
    do_stop "${FORCE}"
    ;;
  restart)
    FORCE=0
    [[ "${1:-}" == "--force" ]] && FORCE=1
    do_stop "${FORCE}"
    do_start
    ;;
  status) do_status ;;
  logs) do_logs "${1:-main}" ;;
  -h|--help)
    sed -n '2,12p' "$0"
    ;;
  *)
    echo "Unknown command: ${CMD}. Use start|stop|restart|status|logs." >&2
    exit 2
    ;;
esac
