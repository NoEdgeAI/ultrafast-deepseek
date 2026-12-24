#!/usr/bin/env python3
"""
Read-only health, VRAM, NUMA, Prometheus metrics, and auxiliary-stage checker
for ultrafast-deepseek. Safe to run while live inference requests are active.

Usage:
    python3 scripts/check_stack.py --base-url http://127.0.0.1:12140
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path


def http_get(url: str, timeout: float = 5.0) -> tuple[int, str]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")
    except Exception as exc:
        return 0, str(exc)


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    targets = (
        "vllm:num_requests_running",
        "vllm:num_requests_waiting",
        "vllm:prefix_cache_hits_total",
        "vllm:prefix_cache_queries_total",
        "vllm:num_preemptions_total",
        "vllm:prompt_tokens_total",
        "vllm:generation_tokens_total",
        "vllm:spec_decode_num_accepted_tokens_total",
        "vllm:spec_decode_num_draft_tokens_total",
    )
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        for key in targets:
            if line.startswith(key):
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        out[key] = out.get(key, 0.0) + float(parts[-1])
                    except ValueError:
                        pass
    return out


def check_gpus() -> list[dict[str, str]]:
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.free,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except Exception:
        return []
    rows = []
    for line in raw.strip().splitlines():
        cols = [c.strip() for c in line.split(",")]
        if len(cols) >= 7:
            rows.append(
                {
                    "index": cols[0],
                    "name": cols[1],
                    "used_mib": cols[2],
                    "free_mib": cols[3],
                    "total_mib": cols[4],
                    "util_pct": cols[5],
                    "temp_c": cols[6],
                }
            )
    return rows


def check_mem_gib() -> dict[str, float]:
    info: dict[str, float] = {}
    p = Path("/proc/meminfo")
    if p.is_file():
        for line in p.read_text().splitlines():
            for k in ("MemTotal", "MemAvailable", "Cached", "Shmem"):
                if line.startswith(k + ":"):
                    info[k] = round(int(line.split()[1]) / (1024 * 1024), 2)
    return info


def check_aux_status(runtime_dir: Path) -> dict[str, object] | None:
    accel = runtime_dir / "engine" / "roadmap" / "accelerator.py"
    if not accel.is_file():
        return None
    try:
        out = subprocess.check_output(
            [sys.executable, str(accel), "status"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
        return json.loads(out)
    except Exception:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only health check for ultrafast-deepseek.")
    parser.add_argument("--base-url", default="http://127.0.0.1:12140", help="OpenAI-compatible server base URL")
    parser.add_argument(
        "--runtime-dir",
        type=Path,
        default=Path(os.environ.get("ULTRAFAST_RUNTIME_DIR", str(Path.home() / "ultrafast-deepseek/runtime"))),
    )
    parser.add_argument("--json", action="store_true", help="Output JSON report")
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    health_code, _ = http_get(f"{base}/health")
    models_code, models_body = http_get(f"{base}/v1/models")
    metrics_code, metrics_body = http_get(f"{base}/metrics")

    models_info = {}
    if models_code == 200:
        try:
            payload = json.loads(models_body)
            data = payload.get("data") or []
            if data:
                models_info = {
                    "id": data[0].get("id"),
                    "max_model_len": data[0].get("max_model_len"),
                }
        except Exception:
            pass

    metrics = parse_prometheus_metrics(metrics_body) if metrics_code == 200 else {}
    gpus = check_gpus()
    mem = check_mem_gib()
    aux = check_aux_status(args.runtime_dir)

    report = {
        "base_url": base,
        "health_http": health_code,
        "models_http": models_code,
        "model": models_info,
        "metrics": metrics,
        "aux_stage": aux,
        "host_memory_gib": mem,
        "gpus": gpus,
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"=== ultrafast-deepseek Stack Status ({base}) ===")
        print(f"  /health       : HTTP {health_code}")
        print(f"  /v1/models    : HTTP {models_code}  {models_info}")
        if metrics:
            running = int(metrics.get("vllm:num_requests_running", 0))
            waiting = int(metrics.get("vllm:num_requests_waiting", 0))
            preempt = int(metrics.get("vllm:num_preemptions_total", 0))
            print(f"  Queue         : running={running} waiting={waiting} preemptions={preempt}")
            drafts = metrics.get("vllm:spec_decode_num_draft_tokens_total", 0.0)
            acc = metrics.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)
            if drafts > 0:
                print(f"  Spec Decode   : accepted={int(acc)} / draft={int(drafts)} ({100.0*acc/drafts:.1f}%)")
        if aux is not None:
            print(f"  Aux TP2 Stage : {aux}")
        if mem:
            print(f"  Host RAM (GiB): {mem}")
        if gpus:
            print("  GPUs:")
            for g in gpus:
                print(
                    f"    GPU {g['index']}: {g['name']} | "
                    f"used {g['used_mib']}/{g['total_mib']} MiB (free {g['free_mib']} MiB) | "
                    f"util {g['util_pct']}% | {g['temp_c']}C"
                )

    ok = health_code == 200 and models_code == 200
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
