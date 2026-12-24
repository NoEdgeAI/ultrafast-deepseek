#!/usr/bin/env python3
"""
End-to-end functional, effort-routing, tool-calling, prefix-cache isolation,
and optional multimodal smoke verification for ultrafast-deepseek.

Usage:
    python3 benchmarks/verify_stack.py --base-url http://127.0.0.1:12140 [--with-vision]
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
from prompts import detect_repetition_loop, make_synthetic_png_data_url


def http_json(url: str, payload: dict | None = None, timeout: float = 180.0) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def chat(
    base_url: str,
    model: str,
    messages: list[dict],
    *,
    effort: str = "max",
    max_tokens: int = 512,
    tools: list[dict] | None = None,
    cache_salt: str | None = None,
) -> dict:
    body: dict[str, object] = {
        "model": model,
        "messages": messages,
        "temperature": 1.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
    }
    if effort == "off":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        body["chat_template_kwargs"] = {"enable_thinking": True}
        body["reasoning_effort"] = effort
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    if cache_salt:
        body["cache_salt"] = cache_salt
    _, resp = http_json(f"{base_url}/v1/chat/completions", body)
    return resp


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify ultrafast-deepseek functionality, efforts, tools, and cache isolation.")
    parser.add_argument("--base-url", default="http://127.0.0.1:12140")
    parser.add_argument("--model", default="ds1214")
    parser.add_argument("--with-vision", action="store_true", help="Include a synthetic PNG image check")
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    failures: list[str] = []

    def check(name: str, ok: bool, detail: str) -> None:
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {name:34s} {detail}")
        if not ok:
            failures.append(f"{name}: {detail}")

    print(f"=== ultrafast-deepseek Verification Suite ({base}) ===")

    # 1. /v1/models check
    try:
        code, models = http_json(f"{base}/v1/models")
        entry = (models.get("data") or [{}])[0]
        model_id = args.model or entry.get("id", "ds1214")
        max_len = int(entry.get("max_model_len") or 0)
        check("models_endpoint", code == 200 and max_len >= 1048576, f"id={model_id} max_model_len={max_len}")
    except Exception as exc:
        check("models_endpoint", False, str(exc))
        return 1

    # 2. Thinking effort matrix (off, low, high, max) at strict T=1.0
    for effort in ("off", "low", "high", "max"):
        t0 = time.perf_counter()
        try:
            resp = chat(
                base,
                model_id,
                [{"role": "user", "content": "Compute 37 * 43 and reply with the exact integer."}],
                effort=effort,
                max_tokens=1024,
                cache_salt=f"verify-{effort}-{uuid.uuid4().hex[:8]}",
            )
            msg = resp["choices"][0]["message"]
            content = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
            loop = detect_repetition_loop(content)
            ok = ("1591" in (msg.get("content") or "")) and not loop
            dt = time.perf_counter() - t0
            check(f"effort_{effort}", ok, f"dt={dt:.2f}s loop={loop} out={(msg.get('content') or '')[:60]!r}")
        except Exception as exc:
            check(f"effort_{effort}", False, str(exc))

    # 3. Tool-calling roundtrip check
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_config_key",
                "description": "Read a named configuration key from the cluster.",
                "parameters": {
                    "type": "object",
                    "properties": {"key": {"type": "string"}},
                    "required": ["key"],
                },
            },
        }
    ]
    try:
        resp = chat(
            base,
            model_id,
            [{"role": "user", "content": "Call read_config_key with key='kv_cache_dtype'."}],
            effort="max",
            max_tokens=1024,
            tools=tools,
            cache_salt=f"verify-tool-{uuid.uuid4().hex[:8]}",
        )
        msg = resp["choices"][0]["message"]
        tcalls = msg.get("tool_calls") or []
        valid_call = False
        if tcalls:
            fn = tcalls[0].get("function", {})
            args_obj = json.loads(fn.get("arguments", "{}"))
            valid_call = fn.get("name") == "read_config_key" and args_obj.get("key") == "kv_cache_dtype"
        check("tool_calling_max", valid_call, f"tool_calls={len(tcalls)}")
    except Exception as exc:
        check("tool_calling_max", False, str(exc))

    # 4. Prefix-cache isolation check (shared prefix, mutated tail token)
    try:
        shared_prefix = "Context record: " + ("alpha beta gamma delta " * 600)
        salt = f"verify-iso-{uuid.uuid4().hex[:8]}"
        r1 = chat(
            base,
            model_id,
            [{"role": "user", "content": shared_prefix + "\nKEY=ORANGE_77. Reply with KEY value only."}],
            effort="off",
            max_tokens=64,
            cache_salt=salt,
        )
        r2 = chat(
            base,
            model_id,
            [{"role": "user", "content": shared_prefix + "\nKEY=COBALT_99. Reply with KEY value only."}],
            effort="off",
            max_tokens=64,
            cache_salt=salt,
        )
        c1 = r1["choices"][0]["message"].get("content") or ""
        c2 = r2["choices"][0]["message"].get("content") or ""
        ok = ("ORANGE_77" in c1) and ("COBALT_99" in c2) and ("ORANGE_77" not in c2)
        check("prefix_cache_isolation", ok, f"r1={c1.strip()[:24]!r} r2={c2.strip()[:24]!r}")
    except Exception as exc:
        check("prefix_cache_isolation", False, str(exc))

    # 5. Optional multimodal synthetic PNG check
    if args.with_vision:
        try:
            png_url = make_synthetic_png_data_url(64, 64)
            resp = chat(
                base,
                model_id,
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Confirm you received this synthetic gradient image in one short sentence."},
                            {"type": "image_url", "image_url": {"url": png_url}},
                        ],
                    }
                ],
                effort="low",
                max_tokens=256,
                cache_salt=f"verify-vis-{uuid.uuid4().hex[:8]}",
            )
            txt = resp["choices"][0]["message"].get("content") or ""
            check("multimodal_png", len(txt.strip()) > 0 and not detect_repetition_loop(txt), f"len={len(txt)}")
        except Exception as exc:
            check("multimodal_png", False, str(exc))

    print(f"\nResult: {len(failures)} failures.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
