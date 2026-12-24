#!/usr/bin/env python3
"""
100% synthetic coding, JSON, tool-calling, multimodal, and 1M-token codebase
prompt generators for ultrafast-deepseek verification and benchmarking.

Zero private datasets or external dependencies (Python stdlib only).
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import struct
import textwrap
import zlib
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class CodingTask:
    task_id: str
    category: str  # "coding" | "json"
    prompt: str
    validator: Callable[[str], tuple[bool, str]]


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S)
    return blocks[-1] if blocks else text


def extract_json_payload(text: str) -> str:
    blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", text, flags=re.S)
    if blocks:
        return blocks[-1].strip()
    m = re.search(r"(\{.*\}|\[.*\])", text, flags=re.S)
    return m.group(1).strip() if m else text.strip()


def detect_repetition_loop(text: str, threshold: int = 1024) -> bool:
    """Return True if text contains >= threshold identical consecutive characters."""
    if len(text) < threshold:
        return False
    run = 1
    prev = text[0]
    for ch in text[1:]:
        if ch == prev:
            run += 1
            if run >= threshold:
                return True
        else:
            prev = ch
            run = 1
    return False


def _exec_validator(test_code: str) -> Callable[[str], tuple[bool, str]]:
    def _validate(response_text: str) -> tuple[bool, str]:
        code = extract_python_code(response_text)
        ns: dict[str, object] = {}
        try:
            exec(compile(code, "<model_output>", "exec"), ns)
            exec(compile(test_code, "<unit_tests>", "exec"), ns)
            return True, "ok"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    return _validate


def _validate_json_inventory(response_text: str) -> tuple[bool, str]:
    raw = extract_json_payload(response_text)
    try:
        data = json.loads(raw)
    except Exception as exc:
        return False, f"invalid JSON: {exc}"
    if not isinstance(data, dict) or "clusters" not in data or "summary" not in data:
        return False, "missing top-level keys 'clusters' or 'summary'"
    clusters = data["clusters"]
    if not isinstance(clusters, list) or len(clusters) != 12:
        return False, f"expected 12 clusters, got {len(clusters) if isinstance(clusters, list) else type(clusters)}"
    total_gpus = 0
    for idx, item in enumerate(clusters):
        for k in ("id", "region", "gpus", "vram_gb", "status"):
            if k not in item:
                return False, f"cluster[{idx}] missing '{k}'"
        total_gpus += int(item["gpus"])
    if int(data["summary"].get("total_gpus", -1)) != total_gpus:
        return False, f"summary.total_gpus mismatch ({data['summary'].get('total_gpus')} != {total_gpus})"
    return True, "ok"


CODING_TASKS: tuple[CodingTask, ...] = (
    CodingTask(
        task_id="interval_scheduler",
        category="coding",
        prompt=textwrap.dedent(
            """\
            Write a self-contained Python 3 module defining `merge_and_schedule(intervals, capacity)` where:
            - `intervals` is a list of `(start, end, weight)` integer tuples (`start < end`, `weight > 0`).
            - Return a dictionary with:
              1. `"merged"`: merged union of overlapping `[start, end)` intervals sorted ascending (adjacent `[a, b)` and `[b, c)` merge).
              2. `"max_overlap"`: maximum number of intervals active simultaneously at any point.
              3. `"max_weight_subset"`: maximum total weight achievable by selecting pairwise non-overlapping intervals (end <= next start).
              4. `"feasible"`: boolean `max_overlap <= capacity`.
            Handle empty inputs and up to 5,000 intervals in O(N log N). Output the final code in a single ```python``` block.
            """
        ),
        validator=_exec_validator(
            textwrap.dedent(
                """\
                r0 = merge_and_schedule([], 1)
                assert r0 == {"merged": [], "max_overlap": 0, "max_weight_subset": 0, "feasible": True}, r0
                r1 = merge_and_schedule([(1, 3, 5), (2, 5, 6), (5, 7, 4), (6, 8, 5)], 2)
                assert r1["merged"] == [(1, 8)], r1
                assert r1["max_overlap"] == 2, r1
                assert r1["max_weight_subset"] == 11, r1  # (2,5,6)+(6,8,5) or (1,3,5)+(6,8,5)? 6+5=11!
                assert r1["feasible"] is True, r1
                r2 = merge_and_schedule([(0, 10, 10), (1, 3, 4), (3, 6, 4), (6, 9, 4)], 1)
                assert r2["max_weight_subset"] == 12, r2
                assert r2["max_overlap"] == 2 and r2["feasible"] is False, r2
                """
            )
        ),
    ),
    CodingTask(
        task_id="lru_ttl_cache",
        category="coding",
        prompt=textwrap.dedent(
            """\
            Implement a Python 3 class `LRUTTLCache(capacity: int)` with O(1) average operations using an explicit
            doubly linked list or `OrderedDict`:
            - `put(key, value, now: float, ttl: float) -> None`: inserts/updates `key` expiring at `now + ttl`.
              If `capacity <= 0`, do nothing. Evict expired items at `now` first if needed, then LRU item.
            - `get(key, now: float, default=None)`: returns value if present and `now < expire_at` (marking MRU),
              otherwise removes expired entry if present and returns `default`.
            - `size(now: float) -> int`: returns count of non-expired keys at `now` (purging expired keys).
            Output only valid Python in a ```python``` block.
            """
        ),
        validator=_exec_validator(
            textwrap.dedent(
                """\
                c = LRUTTLCache(2)
                c.put("a", 1, now=0.0, ttl=5.0)
                c.put("b", 2, now=1.0, ttl=10.0)
                assert c.get("a", now=2.0) == 1
                c.put("c", 3, now=3.0, ttl=10.0)  # evicts b (LRU)
                assert c.get("b", now=3.5) is None
                assert c.get("a", now=5.0) is None  # expired at 5.0
                assert c.size(now=5.0) == 1
                assert c.get("c", now=12.9) == 3
                assert c.get("c", now=13.0) is None
                """
            )
        ),
    ),
    CodingTask(
        task_id="cron_expr_parser",
        category="coding",
        prompt=textwrap.dedent(
            """\
            Write a self-contained Python 3 function `next_runs(expr: str, start_iso: str, count: int) -> list[str]`
            supporting standard 5-field cron expressions (`minute hour dom month dow`):
            - Supports `*`, integers, ranges `a-b`, steps `*/n` and `a-b/n`, and comma-separated lists.
            - `dow` uses `0=Sunday .. 6=Saturday` (and accepts `7` as Sunday).
            - `start_iso` is `"YYYY-MM-DDTHH:MM"` (UTC); search strictly AFTER `start_iso` minute-by-minute or via jumping.
            - Return the next `count` matching timestamps formatted as `"YYYY-MM-DDTHH:MM"`.
            Output your solution in a ```python``` block.
            """
        ),
        validator=_exec_validator(
            textwrap.dedent(
                """\
                assert next_runs("*/15 * * * *", "2026-01-01T00:00", 3) == [
                    "2026-01-01T00:15", "2026-01-01T00:30", "2026-01-01T00:45"
                ]
                assert next_runs("30 2 29 2 *", "2024-02-28T23:00", 2) == [
                    "2024-02-29T02:30", "2028-02-29T02:30"
                ]
                assert next_runs("0 9 * * 1-5", "2026-01-02T09:00", 2) == [
                    "2026-01-05T09:00", "2026-01-06T09:00"
                ]
                """
            )
        ),
    ),
    CodingTask(
        task_id="dag_toposort_critical_path",
        category="coding",
        prompt=textwrap.dedent(
            """\
            Write a Python 3 function `analyze_dag(tasks: dict[str, tuple[int, list[str]]]) -> dict` where
            `tasks[name] = (duration, dependencies)` (all dependencies must finish before `name` starts).
            - Raise `ValueError("cycle")` if a cycle or unknown dependency exists.
            - Return:
              - `"order"`: lexicographically smallest topological order (tie-break ready nodes alphabetically).
              - `"makespan"`: minimum total completion time assuming infinite parallelism.
              - `"critical_nodes"`: sorted list of all task names with zero slack (delaying them increases makespan).
            Provide clean Python in a ```python``` block.
            """
        ),
        validator=_exec_validator(
            textwrap.dedent(
                """\
                g = {
                    "b": (4, ["a"]),
                    "a": (3, []),
                    "c": (2, ["a"]),
                    "d": (5, ["b", "c"]),
                }
                res = analyze_dag(g)
                assert res["order"] == ["a", "b", "c", "d"], res
                assert res["makespan"] == 12, res
                assert res["critical_nodes"] == ["a", "b", "d"], res
                try:
                    analyze_dag({"x": (1, ["y"]), "y": (1, ["x"])})
                    assert False, "expected cycle ValueError"
                except ValueError:
                    pass
                """
            )
        ),
    ),
    CodingTask(
        task_id="json_cluster_inventory",
        category="json",
        prompt=textwrap.dedent(
            """\
            Emit strictly valid JSON (no commentary outside the ```json``` block) describing exactly 12 GPU compute clusters
            with top-level keys `"clusters"` (array of 12 objects) and `"summary"`.
            Each cluster object MUST have exact keys:
            - `"id"`: `"cl-01"` through `"cl-12"`
            - `"region"`: cycle through `"us-west"`, `"eu-central"`, `"ap-east"`
            - `"gpus"`: `8` for odd indices (1,3,5,7,9,11) and `10` for even indices (2,4,6,8,10,12)
            - `"vram_gb"`: `gpus * 48`
            - `"status"`: `"online"`
            The `"summary"` object MUST have `"cluster_count": 12`, `"total_gpus": 108`, `"total_vram_gb": 5184`.
            """
        ),
        validator=_validate_json_inventory,
    ),
)


def build_synthetic_1m_prompt(
    target_tokens: int = 1_000_000,
    salt: str = "cold-trial-0",
) -> tuple[str, dict[str, str]]:
    """
    Deterministically synthesize an approximately `target_tokens` multi-module
    Python codebase containing 3 planted invariants (early, middle, late) derived
    from `salt`, so cold prefill tests both zero-hit throughput and real 1M comprehension.
    """
    digest = hashlib.sha256(salt.encode("utf-8")).hexdigest()
    needle_early = f"ALPHA_{digest[0:8].upper()}"
    needle_mid = f"BETA_{digest[8:16].upper()}"
    needle_late = f"GAMMA_{digest[16:24].upper()}"

    # Each generated module chunk is ~260 tokens (~1,050 chars).
    chars_per_token = 4.05
    target_chars = int(target_tokens * chars_per_token)
    header = (
        f"# Synthetic Repository Snapshot | salt={salt}\n"
        f"# Task: Scan the entire codebase below and answer the final question accurately.\n\n"
    )
    chunks: list[str] = [header]
    total_chars = len(header)
    mod_idx = 0
    mid_inserted = False
    early_inserted = False

    while total_chars < target_chars:
        h = hashlib.blake2b(f"{salt}:{mod_idx}".encode(), digest_size=8).hexdigest()
        extra = ""
        if not early_inserted and total_chars > int(target_chars * 0.05):
            extra = f'    EARLY_SIGNATURE = "{needle_early}"  # planted checkpoint 1\n'
            early_inserted = True
        elif not mid_inserted and total_chars > int(target_chars * 0.50):
            extra = f'    MIDDLE_SIGNATURE = "{needle_mid}"  # planted checkpoint 2\n'
            mid_inserted = True

        block = (
            f"# --- module_{mod_idx:05d}.py (rev {h}) ---\n"
            f"class ServiceNode{mod_idx:05d}:\n"
            f'    NODE_TAG = "node-{mod_idx:05d}-{h[:6]}"\n'
            f"{extra}"
            f"    def __init__(self, shard_id: int = {mod_idx % 8}, limit: int = {(mod_idx * 17) % 4096 + 64}):\n"
            f"        self.shard_id = shard_id\n"
            f"        self.limit = limit\n"
            f"        self.weights = [{(mod_idx + 1) % 97}, {(mod_idx + 7) % 89}, {(mod_idx + 13) % 83}, {(mod_idx + 29) % 79}]\n\n"
            f"    def compute_metric(self, values: list[int]) -> int:\n"
            f"        acc = self.shard_id * 31 + self.limit\n"
            f"        for idx, v in enumerate(values):\n"
            f"            acc = (acc + v * self.weights[idx & 3]) & 0xFFFFFFFF\n"
            f"        return acc\n\n"
        )
        chunks.append(block)
        total_chars += len(block)
        mod_idx += 1

    footer = (
        f"# --- module_final.py ---\n"
        f"class FinalRegistry:\n"
        f'    LATE_SIGNATURE = "{needle_late}"  # planted checkpoint 3\n\n'
        "Question: Return a single JSON object containing the exact string values of "
        '`EARLY_SIGNATURE`, `MIDDLE_SIGNATURE`, and `LATE_SIGNATURE` found in the repository above, '
        'using keys `"early"`, `"middle"`, and `"late"`.\n'
    )
    chunks.append(footer)

    expected = {"early": needle_early, "middle": needle_mid, "late": needle_late}
    return "".join(chunks), expected


def make_synthetic_png_data_url(width: int = 64, height: int = 64) -> str:
    """Create a valid tiny RGB PNG data URL using only stdlib zlib/struct."""
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type 0
        for x in range(width):
            raw.extend(((x * 4) & 255, (y * 4) & 255, ((x + y) * 2) & 255))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), level=6))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


if __name__ == "__main__":
    # Quick self-check of synthetic prompts and generators
    sample_prompt, expected = build_synthetic_1m_prompt(target_tokens=2048, salt="selfcheck")
    assert all(v in sample_prompt for v in expected.values())
    assert make_synthetic_png_data_url().startswith("data:image/png;base64,")
    assert not detect_repetition_loop("abc" * 50)
    assert detect_repetition_loop("x" * 1024)
    print(f"prompts.py self-check OK ({len(CODING_TASKS)} tasks, sample 2K prompt len={len(sample_prompt)} chars)")
