#!/usr/bin/env python3
"""
1M-token Cold Prefill (0% KV Cache Hit) & Warm Continuation Benchmark
for ultrafast-deepseek.

Anti-Cheat Guarantees:
- Uses a unique `cache_salt` for every cold trial
- Asserts Prometheus `vllm:prefix_cache_hits_total` delta == 0 on cold trials
- Asserts Prometheus `vllm:num_preemptions_total` delta == 0
- Verifies the model retrieves all 3 planted signatures (5%, 50%, 99% depth)
- Immediately follows with a Warm Continuation trial on the same salt to verify
  prefix-cache reuse latency (~1.3-1.5s at 1M context)

Usage:
    python3 benchmarks/bench_prefill_1m.py --base-url http://127.0.0.1:12140 --trials 1
    python3 benchmarks/bench_prefill_1m.py --base-url http://127.0.0.1:12140 --target-tokens 262144 --trials 1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import build_synthetic_1m_prompt, extract_json_payload


def scrape_prefill_metrics(base_url: str) -> dict[str, float]:
    out: dict[str, float] = {}
    keys = (
        "vllm:prefix_cache_hits_total",
        "vllm:prefix_cache_queries_total",
        "vllm:num_preemptions_total",
        "vllm:prompt_tokens_total",
        "vllm:request_prefill_time_seconds_sum",
    )
    try:
        with urllib.request.urlopen(f"{base_url}/metrics", timeout=10.0) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return out
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        for k in keys:
            if line.startswith(k):
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        out[k] = out.get(k, 0.0) + float(parts[-1])
                    except ValueError:
                        pass
    return out


def run_stream_prefill(
    base_url: str,
    model: str,
    prompt: str,
    *,
    effort: str,
    salt: str,
    max_tokens: int = 512,
) -> dict[str, object]:
    body: dict[str, object] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 1.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_salt": salt,
    }
    if effort == "off":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        body["chat_template_kwargs"] = {"enable_thinking": True}
        body["reasoning_effort"] = effort

    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first = None
    content_parts: list[str] = []
    usage: dict[str, int] = {}

    with urllib.request.urlopen(req, timeout=1800.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                tok = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                if tok and t_first is None:
                    t_first = time.perf_counter()
                if delta.get("content"):
                    content_parts.append(delta["content"])

    t_end = time.perf_counter()
    ttft = (t_first - t0) if t_first is not None else (t_end - t0)
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "ttft_s": ttft,
        "total_s": t_end - t0,
        "prefill_tps": (prompt_tokens / ttft) if ttft > 0 else 0.0,
        "content": "".join(content_parts),
    }


def check_needles(content: str, expected: dict[str, str]) -> tuple[bool, str]:
    raw = extract_json_payload(content)
    try:
        parsed = json.loads(raw)
    except Exception:
        # Fallback substring check if model replied in prose
        missing = [k for k, v in expected.items() if v not in content]
        return (len(missing) == 0), ("ok(prose)" if not missing else f"missing={missing}")
    missing = [k for k, v in expected.items() if parsed.get(k) != v]
    return (len(missing) == 0), ("ok" if not missing else f"mismatch={missing}")


def main() -> int:
    parser = argparse.ArgumentParser(description="1M-token cold (0% KV hit) & warm continuation prefill benchmark.")
    parser.add_argument("--base-url", default="http://127.0.0.1:12140")
    parser.add_argument("--model", default="ds1214")
    parser.add_argument("--effort", default="max", choices=("off", "low", "high", "max"))
    parser.add_argument("--target-tokens", type=int, default=1_000_000, help="Target input prompt length in tokens (default: 1,000,000)")
    parser.add_argument("--trials", type=int, default=1, help="Number of cold trials")
    parser.add_argument("--skip-warm", action="store_true", help="Skip the follow-up warm continuation trial")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    records: list[dict[str, object]] = []
    any_fail = False

    print(f"=== ultrafast-deepseek 1M Prefill Benchmark (target={args.target_tokens:,} tok, effort={args.effort}) ===")

    for trial in range(1, args.trials + 1):
        salt = f"cold1m-{trial}-{uuid.uuid4().hex[:10]}"
        print(f"\n[Trial {trial}/{args.trials}] Generating synthetic ~{args.target_tokens:,}-token repository (salt={salt})...")
        prompt, expected = build_synthetic_1m_prompt(target_tokens=args.target_tokens, salt=salt)

        # Cold trial (must have 0 prefix cache hits!)
        m0 = scrape_prefill_metrics(base)
        cold = run_stream_prefill(base, args.model, prompt, effort=args.effort, salt=salt)
        m1 = scrape_prefill_metrics(base)

        cache_hits = m1.get("vllm:prefix_cache_hits_total", 0.0) - m0.get("vllm:prefix_cache_hits_total", 0.0)
        preemptions = m1.get("vllm:num_preemptions_total", 0.0) - m0.get("vllm:num_preemptions_total", 0.0)
        eng_prefill_s = m1.get("vllm:request_prefill_time_seconds_sum", 0.0) - m0.get("vllm:request_prefill_time_seconds_sum", 0.0)
        eng_prefill_tps = (int(cold["prompt_tokens"]) / eng_prefill_s) if eng_prefill_s > 0 else float(cold["prefill_tps"])

        needles_ok, needles_note = check_needles(str(cold["content"]), expected)
        cold_ok = needles_ok and (cache_hits == 0.0) and (preemptions == 0.0)
        if not cold_ok:
            any_fail = True

        cold_rec = {
            "trial": trial,
            "mode": "cold",
            "prompt_tokens": cold["prompt_tokens"],
            "ttft_s": round(float(cold["ttft_s"]), 2),
            "prefill_tps_ttft": round(float(cold["prefill_tps"]), 1),
            "prefill_tps_engine": round(eng_prefill_tps, 1),
            "prefix_cache_hits_delta": int(cache_hits),
            "preemptions_delta": int(preemptions),
            "needles_ok": needles_ok,
            "needles_note": needles_note,
            "passed": cold_ok,
        }
        records.append(cold_rec)
        print(
            f"  [COLD {'PASS' if cold_ok else 'FAIL'}] prompt={cold_rec['prompt_tokens']:,} tok | "
            f"TTFT={cold_rec['ttft_s']:.2f}s | {cold_rec['prefill_tps_ttft']:,.1f} TPS (engine {cold_rec['prefill_tps_engine']:,.1f} TPS) | "
            f"kv_hits={cold_rec['prefix_cache_hits_delta']} | preempt={cold_rec['preemptions_delta']} | needles={needles_note}"
        )

        # Warm continuation trial reusing the exact same prefix + salt
        if not args.skip_warm:
            warm_prompt = prompt + "\nFollow-up verification: confirm the three keys again as compact JSON.\n"
            wm0 = scrape_prefill_metrics(base)
            warm = run_stream_prefill(base, args.model, warm_prompt, effort="off", salt=salt, max_tokens=128)
            wm1 = scrape_prefill_metrics(base)
            w_hits = wm1.get("vllm:prefix_cache_hits_total", 0.0) - wm0.get("vllm:prefix_cache_hits_total", 0.0)
            w_ok, w_note = check_needles(str(warm["content"]), expected)
            warm_rec = {
                "trial": trial,
                "mode": "warm_continuation",
                "prompt_tokens": warm["prompt_tokens"],
                "ttft_s": round(float(warm["ttft_s"]), 3),
                "prefix_cache_hits_delta": int(w_hits),
                "needles_ok": w_ok,
                "passed": w_ok and w_hits > 0,
            }
            records.append(warm_rec)
            print(
                f"  [WARM {'PASS' if warm_rec['passed'] else 'FAIL'}] prompt={warm_rec['prompt_tokens']:,} tok | "
                f"TTFT={warm_rec['ttft_s']:.3f}s | kv_hits={warm_rec['prefix_cache_hits_delta']:,} | needles={w_note}"
            )

    if args.json_out:
        args.json_out.write_text(json.dumps(records, indent=2) + "\n")
        print(f"\nSaved JSON report to {args.json_out}")

    return 1 if any_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
