#!/usr/bin/env python3
"""
Honest single-stream (batch=1) decode benchmark for ultrafast-deepseek.

Enforces strict anti-cheat gates:
- batch = 1 sequential streaming execution
- temperature = 1.0, top_p = 1.0 (DeepSeek official thinking spec)
- Measures BOTH Prometheus engine decode TPS (request_decode_time_seconds)
  AND client streaming TPS (split by reasoning vs code/content)
- Tracks draft acceptance rate & tokens/step from Prometheus counters
- Runs automated unit-test assertions + repetition-loop detection (>=1024 identical chars)

Usage:
    python3 benchmarks/bench_decode.py --base-url http://127.0.0.1:12140 --effort max --runs 1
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
from prompts import CODING_TASKS, detect_repetition_loop


def scrape_metrics(base_url: str) -> dict[str, float]:
    out: dict[str, float] = {}
    keys = (
        "vllm:generation_tokens_total",
        "vllm:request_decode_time_seconds_sum",
        "vllm:request_decode_time_seconds_count",
        "vllm:spec_decode_num_drafts_total",
        "vllm:spec_decode_num_draft_tokens_total",
        "vllm:spec_decode_num_accepted_tokens_total",
        "vllm:num_preemptions_total",
    )
    try:
        with urllib.request.urlopen(f"{base_url}/metrics", timeout=5.0) as resp:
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


def stream_chat(
    base_url: str,
    model: str,
    prompt: str,
    *,
    effort: str,
    max_tokens: int,
    salt: str,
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

    t_start = time.perf_counter()
    t_first = None
    t_first_content = None
    t_end = t_start
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    usage: dict[str, int] = {}

    with urllib.request.urlopen(req, timeout=600.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                t_end = time.perf_counter()
                break
            chunk = json.loads(payload)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
            ct = delta.get("content") or ""
            now = time.perf_counter()
            if (rc or ct) and t_first is None:
                t_first = now
            if ct and t_first_content is None:
                t_first_content = now
            if rc:
                reasoning_parts.append(rc)
            if ct:
                content_parts.append(ct)
            t_end = now

    ttft = (t_first - t_start) if t_first is not None else (t_end - t_start)
    stream_decode_s = max(1e-6, t_end - (t_first or t_start))
    out_tokens = int(usage.get("completion_tokens", 0))
    stream_tps = max(0, out_tokens - 1) / stream_decode_s if out_tokens > 1 else 0.0

    return {
        "ttft_s": ttft,
        "stream_decode_s": stream_decode_s,
        "stream_tps": stream_tps,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": out_tokens,
        "reasoning": "".join(reasoning_parts),
        "content": "".join(content_parts),
        "reasoning_s": ((t_first_content - t_first) if (t_first and t_first_content) else 0.0),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch=1 decode benchmark (engine + stream TPS) for ultrafast-deepseek.")
    parser.add_argument("--base-url", default="http://127.0.0.1:12140")
    parser.add_argument("--model", default="ds1214")
    parser.add_argument("--effort", default="max", choices=("off", "low", "high", "max"))
    parser.add_argument("--runs", type=int, default=1, help="Number of passes over all synthetic tasks")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save JSON benchmark results")
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    results: list[dict[str, object]] = []

    print(f"=== ultrafast-deepseek Single-Stream Decode Benchmark (effort={args.effort}, T=1.0, batch=1) ===")
    print(f"{'TASK':26s} {'CAT':6s} {'PASS':5s} {'OUT_TOK':7s} {'ENG_TPS':8s} {'STR_TPS':8s} {'TOK/ST':6s} {'ACC%':6s} {'MS/ST':6s}")

    for run_idx in range(args.runs):
        for task in CODING_TASKS:
            salt = f"decode-r{run_idx}-{task.task_id}-{uuid.uuid4().hex[:8]}"
            m0 = scrape_metrics(base)
            res = stream_chat(
                base,
                args.model,
                task.prompt,
                effort=args.effort,
                max_tokens=args.max_tokens,
                salt=salt,
            )
            m1 = scrape_metrics(base)

            full_text = f"{res['reasoning']}\n{res['content']}"
            has_loop = detect_repetition_loop(full_text)
            passed, reason = (False, "repetition_loop>=1024") if has_loop else task.validator(str(res["content"]))

            d_gen = m1.get("vllm:generation_tokens_total", 0.0) - m0.get("vllm:generation_tokens_total", 0.0)
            d_dec_s = m1.get("vllm:request_decode_time_seconds_sum", 0.0) - m0.get("vllm:request_decode_time_seconds_sum", 0.0)
            d_drafts = m1.get("vllm:spec_decode_num_drafts_total", 0.0) - m0.get("vllm:spec_decode_num_drafts_total", 0.0)
            d_dtok = m1.get("vllm:spec_decode_num_draft_tokens_total", 0.0) - m0.get("vllm:spec_decode_num_draft_tokens_total", 0.0)
            d_acc = m1.get("vllm:spec_decode_num_accepted_tokens_total", 0.0) - m0.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)

            eng_tps = (max(0.0, d_gen - 1.0) / d_dec_s) if d_dec_s > 0 else float(res["stream_tps"])
            tok_per_step = (d_gen / d_drafts) if d_drafts > 0 else 0.0
            acc_pct = (100.0 * d_acc / d_dtok) if d_dtok > 0 else 0.0
            ms_per_step = (1000.0 * d_dec_s / d_drafts) if d_drafts > 0 else 0.0

            row = {
                "run": run_idx,
                "task_id": task.task_id,
                "category": task.category,
                "passed": passed,
                "reason": reason,
                "output_tokens": int(res["completion_tokens"]),
                "engine_decode_s": round(d_dec_s, 4),
                "engine_tps": round(eng_tps, 2),
                "stream_tps": round(float(res["stream_tps"]), 2),
                "ttft_s": round(float(res["ttft_s"]), 3),
                "tok_per_step": round(tok_per_step, 2),
                "accept_pct": round(acc_pct, 2),
                "ms_per_step": round(ms_per_step, 2),
            }
            results.append(row)
            print(
                f"{task.task_id:26s} {task.category:6s} {'OK' if passed else 'FAIL':5s} "
                f"{row['output_tokens']:7d} {row['engine_tps']:8.1f} {row['stream_tps']:8.1f} "
                f"{row['tok_per_step']:6.2f} {row['accept_pct']:6.1f} {row['ms_per_step']:6.2f}"
            )
            if not passed:
                print(f"    -> failure detail: {reason}", file=sys.stderr)

    # Aggregate by category (including all elapsed time in denominators)
    print("\n=== Aggregate Summary ===")
    for cat in ("coding", "json"):
        subset = [r for r in results if r["category"] == cat]
        if not subset:
            continue
        tot_tok = sum(int(r["output_tokens"]) for r in subset)
        tot_eng_s = sum(float(r["engine_decode_s"]) for r in subset)
        agg_tps = (tot_tok / tot_eng_s) if tot_eng_s > 0 else (sum(float(r["stream_tps"]) for r in subset) / len(subset))
        ok_cnt = sum(1 for r in subset if r["passed"])
        print(f"  {cat:8s}: {agg_tps:6.1f} TPS aggregate engine decode | pass {ok_cnt}/{len(subset)} | total_tokens={tot_tok}")

    if args.json_out:
        args.json_out.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved JSON report to {args.json_out}")

    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
