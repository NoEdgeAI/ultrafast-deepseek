#!/usr/bin/env python3
"""
Auto-detect GPU PCIe topology, NUMA affinity, BAR1 size, and Host RAM to
generate an optimal 8+2 (or 8-GPU TP8-only) environment file (`env.generated`)
for ultrafast-deepseek.

Usage:
    python3 scripts/detect_topology.py
    python3 scripts/detect_topology.py --write-env env.generated
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class GPUInfo:
    index: int
    name: str
    memory_mib: int
    bus_id: str
    pcie_gen: int
    pcie_width: int
    bar1_mib: int
    numa_node: int
    compute_cap: str


def run_text(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True)
    except Exception:
        return ""


def parse_gpus() -> list[GPUInfo]:
    csv = run_text(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,pci.bus_id,pcie.link.gen.max,pcie.link.width.max,compute_cap",
            "--format=csv,noheader,nounits",
        ]
    )
    if not csv.strip():
        return []

    # Query BAR1 total per GPU
    bar1_map: dict[int, int] = {}
    q_mem = run_text(["nvidia-smi", "-q", "-d", "MEMORY"])
    cur_idx = -1
    in_bar1 = False
    for line in q_mem.splitlines():
        if line.startswith("GPU "):
            cur_idx += 1
            in_bar1 = False
        elif "BAR1 Memory Usage" in line:
            in_bar1 = True
        elif in_bar1 and "Total" in line:
            m = re.search(r"(\d+)\s*MiB", line)
            if m:
                bar1_map[cur_idx] = int(m.group(1))
            in_bar1 = False

    # Query NUMA affinity from nvidia-smi topo -m
    numa_map: dict[int, int] = {}
    topo = run_text(["nvidia-smi", "topo", "-m"])
    for line in topo.splitlines():
        m = re.match(r"^GPU(\d+)\s+.*?\s+(\d+)(?:\s+\S+)?\s*$", line)
        if m:
            # More reliable: read from /sys/bus/pci/devices/<bus>/numa_node below
            pass

    gpus: list[GPUInfo] = []
    for raw in csv.strip().splitlines():
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) < 7:
            continue
        idx = int(parts[0])
        bus_id = parts[3].lower()
        # Normalize 00000000:xx:yy.z -> 0000:xx:yy.z for sysfs
        sys_bus = bus_id[4:] if len(bus_id) == 16 and bus_id.startswith("00000000:") else bus_id
        numa_node = numa_map.get(idx, 0)
        numa_path = Path(f"/sys/bus/pci/devices/{sys_bus}/numa_node")
        if numa_path.is_file():
            try:
                val = int(numa_path.read_text().strip())
                numa_node = max(0, val)
            except ValueError:
                pass
        gpus.append(
            GPUInfo(
                index=idx,
                name=parts[1],
                memory_mib=int(float(parts[2])),
                bus_id=bus_id,
                pcie_gen=int(parts[4]) if parts[4].isdigit() else 4,
                pcie_width=int(parts[5]) if parts[5].isdigit() else 16,
                bar1_mib=bar1_map.get(idx, 256),
                numa_node=numa_node,
                compute_cap=parts[6],
            )
        )
    return gpus


def parse_topo_matrix() -> dict[tuple[int, int], str]:
    topo = run_text(["nvidia-smi", "topo", "-m"])
    links: dict[tuple[int, int], str] = {}
    headers: list[int] = []
    for line in topo.splitlines():
        clean = re.sub(r"\x1b\[[0-9;]*m", "", line).strip()
        if not headers and clean.startswith("GPU0"):
            headers = [int(x[3:]) for x in clean.split() if x.startswith("GPU")]
            continue
        m = re.match(r"^GPU(\d+)\s+(.*)$", clean)
        if m and headers:
            src = int(m.group(1))
            cols = m.group(2).split()
            for dst, val in zip(headers, cols):
                links[(src, dst)] = val
    return links


def parse_numa_cpus() -> dict[int, list[int]]:
    nodes: dict[int, list[int]] = {}
    base = Path("/sys/devices/system/node")
    if not base.is_dir():
        return {0: list(range(os.cpu_count() or 16))}
    for node_dir in sorted(base.glob("node[0-9]*")):
        idx = int(node_dir.name[4:])
        cpulist_path = node_dir / "cpulist"
        if not cpulist_path.is_file():
            continue
        cpus: list[int] = []
        for span in cpulist_path.read_text().strip().split(","):
            if not span:
                continue
            if "-" in span:
                lo, hi = map(int, span.split("-"))
                cpus.extend(range(lo, hi + 1))
            else:
                cpus.append(int(span))
        nodes[idx] = sorted(cpus)
    return nodes or {0: list(range(os.cpu_count() or 16))}


def parse_mem_gib() -> tuple[float, float]:
    total_kb = avail_kb = 0
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
    return total_kb / (1024 * 1024), avail_kb / (1024 * 1024)


def compress_cpu_range(cpus: list[int]) -> str:
    if not cpus:
        return "0-7"
    cpus = sorted(set(cpus))
    spans: list[str] = []
    start = prev = cpus[0]
    for c in cpus[1:]:
        if c == prev + 1:
            prev = c
        else:
            spans.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = c
    spans.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(spans)


def choose_gpu_split(
    gpus: list[GPUInfo], links: dict[tuple[int, int], str]
) -> tuple[list[GPUInfo], list[GPUInfo]]:
    """
    Choose 8 Main TP8 GPUs maximizing single-NUMA density + PCIe width,
    and 2 Auxiliary TP2 GPUs (preferring a PHB/PIX pair on the less-populated NUMA node).
    """
    if len(gpus) < 8:
        return gpus, []
    if len(gpus) == 8:
        return sorted(gpus, key=lambda g: g.index), []

    # Group GPUs by NUMA node
    by_numa: dict[int, list[GPUInfo]] = {}
    for g in gpus:
        by_numa.setdefault(g.numa_node, []).append(g)

    # Prefer keeping the largest NUMA socket dense in MAIN, and carving 2 aux GPUs from a secondary socket
    numa_order = sorted(by_numa.keys(), key=lambda n: (-len(by_numa[n]), n))
    aux_candidates: list[tuple[int, GPUInfo, GPUInfo]] = []

    for node in reversed(numa_order):
        group = by_numa[node]
        if len(group) < 2:
            continue
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                link = links.get((a.index, b.index), "NODE")
                # Prefer PHB/PIX pair for fast TP2; prefer picking lower PCIe-width cards if heterogeneous
                pair_score = 3 if link in ("PIX", "PXB", "PHB") else 1
                width_penalty = -(a.pcie_width + b.pcie_width)
                # Slightly prefer keeping GPU 0,1 in Main if all equal (matches standard 0,1,4..9 layout)
                zero_penalty = -1 if (0 in (a.index, b.index)) else 0
                score = pair_score * 100 + width_penalty + zero_penalty
                aux_candidates.append((score, a, b))

    if aux_candidates:
        aux_candidates.sort(key=lambda x: (-x[0], x[1].index, x[2].index))
        aux = sorted([aux_candidates[0][1], aux_candidates[0][2]], key=lambda g: g.index)
    else:
        aux = sorted(gpus[-2:], key=lambda g: g.index)

    aux_ids = {g.index for g in aux}
    main = sorted([g for g in gpus if g.index not in aux_ids], key=lambda g: g.index)[:8]
    return main, aux


def assign_numa_cpus(
    main: list[GPUInfo], aux: list[GPUInfo], numa_cpus: dict[int, list[int]]
) -> tuple[list[int], list[str], int, str]:
    """Partition each NUMA node's CPU cores cleanly across Main ranks and Aux worker."""
    node_consumers: dict[int, list[tuple[str, int]]] = {}
    for rank, g in enumerate(main):
        node_consumers.setdefault(g.numa_node, []).append(("main", rank))
    aux_node = aux[0].numa_node if aux else 0
    if aux:
        # Reserve 2 shares on aux_node for the 2-GPU aux worker
        node_consumers.setdefault(aux_node, []).append(("aux", 0))
        node_consumers.setdefault(aux_node, []).append(("aux", 1))

    main_cpu_map: dict[int, str] = {}
    aux_cpus: list[int] = []

    for node, consumers in node_consumers.items():
        pool = numa_cpus.get(node) or next(iter(numa_cpus.values()))
        n = max(1, len(consumers))
        chunk = max(1, len(pool) // n)
        for idx, (kind, slot) in enumerate(consumers):
            lo = idx * chunk
            hi = len(pool) if idx == n - 1 else (idx + 1) * chunk
            slice_cpus = pool[lo:hi] or pool[:chunk]
            if kind == "main":
                main_cpu_map[slot] = compress_cpu_range(slice_cpus)
            else:
                aux_cpus.extend(slice_cpus)

    main_nodes = [g.numa_node for g in main]
    main_cpus = [main_cpu_map[r] for r in range(len(main))]
    return main_nodes, main_cpus, aux_node, compress_cpu_range(aux_cpus)


def recommend_cuda_arch(gpus: list[GPUInfo]) -> str:
    if not gpus:
        return "sm_89"
    cap = gpus[0].compute_cap.replace(".", "")
    return f"sm_{cap}" if cap.isdigit() else "sm_89"


def main() -> int:
    parser = argparse.ArgumentParser(description="Detect GPU/PCIe/NUMA topology for ultrafast-deepseek.")
    parser.add_argument("--write-env", type=Path, default=None, help="Write shell environment assignments to this file")
    parser.add_argument("--json", action="store_true", help="Emit topology summary as JSON")
    args = parser.parse_args()

    gpus = parse_gpus()
    links = parse_topo_matrix()
    numa_cpus = parse_numa_cpus()
    mem_total_gib, mem_avail_gib = parse_mem_gib()

    if not gpus:
        print("WARNING: nvidia-smi detected 0 GPUs (running on non-GPU host?). Emitting reference 10x 4090 template.", file=sys.stderr)
        summary = {
            "gpu_count": 0,
            "cuda_arch": "sm_89",
            "has_nvlink": False,
            "host_ar": 1,
            "main_gpus": "0,1,4,5,6,7,8,9",
            "aux_gpus": "2,3",
            "enable_aux_prefill": 1,
            "numa_bind_nodes": "0 0 1 1 1 1 1 1",
            "numa_bind_cpus": "0-15 32-47 64-71 72-79 80-87 88-95 96-103 104-111",
            "aux_numa_node": 0,
            "aux_cpu_list": "16-31,48-63",
            "mem_total_gib": round(mem_total_gib, 1),
            "mem_avail_gib": round(mem_avail_gib, 1),
        }
    else:
        main, aux = choose_gpu_split(gpus, links)
        main_nodes, main_cpus, aux_node, aux_cpu_str = assign_numa_cpus(main, aux, numa_cpus)
        has_nvlink = any(v.startswith("NV") for v in links.values())
        small_bar1 = any(g.bar1_mib <= 512 for g in main)
        host_ar = 0 if (has_nvlink and not small_bar1) else 1
        summary = {
            "gpu_count": len(gpus),
            "gpu_model": gpus[0].name,
            "vram_mib": gpus[0].memory_mib,
            "bar1_mib": min(g.bar1_mib for g in main),
            "cuda_arch": recommend_cuda_arch(main),
            "has_nvlink": has_nvlink,
            "host_ar": host_ar,
            "main_gpus": ",".join(str(g.index) for g in main),
            "aux_gpus": ",".join(str(g.index) for g in aux),
            "enable_aux_prefill": 1 if len(aux) == 2 else 0,
            "numa_bind_nodes": " ".join(str(n) for n in main_nodes),
            "numa_bind_cpus": " ".join(main_cpus),
            "aux_numa_node": aux_node,
            "aux_cpu_list": aux_cpu_str,
            "mem_total_gib": round(mem_total_gib, 1),
            "mem_avail_gib": round(mem_avail_gib, 1),
        }

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print("=== ultrafast-deepseek Topology Detection ===")
        for k, v in summary.items():
            print(f"  {k:22s}: {v}")
        if summary["mem_total_gib"] > 0 and summary["mem_total_gib"] < 300:
            print(
                f"\nWARNING: Host RAM is {summary['mem_total_gib']} GiB (<300 GiB). "
                "DeepSeek-V4.1-Flash CPU-offloaded Engram requires ~189 GiB RAM; 512 GiB recommended.",
                file=sys.stderr,
            )

    if args.write_env:
        env_text = f"""# Generated by scripts/detect_topology.py
export CUDA_ARCH="{summary['cuda_arch']}"
export CPU_ARCH="native"
export MAIN_GPUS="{summary['main_gpus']}"
export AUX_GPUS="{summary['aux_gpus']}"
export ENABLE_AUX_PREFILL="{summary['enable_aux_prefill']}"
export DS1214_HOST_AR="{summary['host_ar']}"
export NCCL_P2P_DISABLE="{summary['host_ar']}"
export NUMA_BIND_NODES="{summary['numa_bind_nodes']}"
export NUMA_BIND_CPUS="{summary['numa_bind_cpus']}"
export AUX_NUMA_NODE="{summary['aux_numa_node']}"
export AUX_CPU_LIST="{summary['aux_cpu_list']}"
"""
        args.write_env.write_text(env_text)
        print(f"\nWrote environment configuration to {args.write_env}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
