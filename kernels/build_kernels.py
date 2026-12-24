#!/usr/bin/env python3
"""
Unified source-only CUDA/C++ kernel builder for ultrafast-deepseek (R530).

Compiles all custom SM89 (or user-specified CUDA arch) shared libraries from
`kernels/src/` and installs them into the Main TP8 vLLM tree, Auxiliary TP2
vLLM tree, and runtime directory (`$ULTRAFAST_RUNTIME_DIR`).

Usage:
    python3 kernels/build_kernels.py --list
    python3 kernels/build_kernels.py --arch sm_89 --cpu-arch native --jobs 8 \
        --install-main /path/to/vllm-main \
        --install-aux /path/to/vllm-aux \
        --runtime-dir /path/to/runtime
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "kernels" / "src"


@dataclass(frozen=True)
class KernelTarget:
    name: str
    output: str
    sources: tuple[str, ...]
    tier: str = "core"  # "core" | "extended"
    compiler: str = "nvcc"  # "nvcc" | "g++" | "mixed"
    include_dirs: tuple[str, ...] = ()
    extra_flags: tuple[str, ...] = ()
    needs_wavecpu: bool = False
    needs_pending: bool = False
    needs_torch: bool = False
    needs_vllm_csrc: bool = False
    needs_flashinfer: bool = False
    link_libs: tuple[str, ...] = ()
    install_main: tuple[str, ...] = ()
    install_aux: tuple[str, ...] = ()
    install_runtime: tuple[str, ...] = ()


# Declarative manifest of all R530 custom CUDA/C++ shared libraries.
# Paths in `sources` and `include_dirs` are relative to `kernels/src/`.
TARGETS: tuple[KernelTarget, ...] = (
    # --- 1. Host-SHM Deterministic AVX2 AllReduce & P2P-Free Transport ---
    KernelTarget(
        name="p102link",
        output="libp102link.so",
        sources=(
            "engine/balance/link.cpp",
            "engine/balance/xfer.cu",
            "engine/balance/bulk.cu",
        ),
        compiler="mixed",
        include_dirs=("engine/balance", "engine"),
        link_libs=("pthread",),
        install_main=("vllm_sm80/distributed/libp102link.so",),
        install_aux=("vllm_sm80/distributed/libp102link.so",),
    ),
    KernelTarget(
        name="bulk",
        output="libbulk.so",
        sources=("engine/balance/bulk.cu",),
        include_dirs=("engine/balance", "engine"),
        install_main=("vllm_sm80/distributed/libbulk.so",),
        install_aux=("vllm_sm80/distributed/libbulk.so",),
    ),
    KernelTarget(
        name="wave",
        output="libwave.so",
        sources=("engine/decode/wave.cu",),
        include_dirs=("engine/decode",),
        needs_wavecpu=True,
        link_libs=("pthread",),
        install_main=("vllm_sm80/distributed/libwave.so",),
    ),
    KernelTarget(
        name="pipe8",
        output="libpipe8.so",
        sources=("engine/decode/pipeline8.cu",),
        include_dirs=("engine/decode",),
        needs_wavecpu=True,
        link_libs=("pthread",),
        install_main=("vllm_sm80/distributed/libpipe8.so",),
    ),
    KernelTarget(
        name="packed_ar",
        output="libpacked_ar.so",
        sources=("engine/decode/packed_ar.cu",),
        include_dirs=("engine/decode",),
        needs_wavecpu=True,
        link_libs=("pthread",),
        install_main=("vllm_sm80/distributed/libpacked_ar.so",),
    ),
    KernelTarget(
        name="pair",
        output="libpair.so",
        sources=("engine/roadmap/pair.cu",),
        install_aux=("vllm/distributed/device_communicators/libpair.so",),
    ),
    KernelTarget(
        name="pair357",
        output="libpair357.so",
        sources=(
            "r11/img19/route347/host357.cpp",
            "r11/img19/route347/async357.cu",
        ),
        compiler="mixed",
        include_dirs=("r11/img19/route347",),
        link_libs=("pthread",),
        install_main=("vllm_sm80/distributed/libpair357.so",),
        install_runtime=("r11/img19/route347/libpair357.so",),
    ),
    KernelTarget(
        name="row380",
        output="librow380.so",
        sources=("r11/img19/route347/row380.cu",),
        include_dirs=("r11/img19/route347",),
        install_main=("vllm_sm80/distributed/librow380.so",),
        install_runtime=("r11/img19/route347/librow380.so",),
    ),
    # --- 2. AllReduce Wait-Window L2 Prefetch & Online MoE History ---
    KernelTarget(
        name="warm16",
        output="libwarm16.so",
        sources=("r11/heat/warm.cu",),
        include_dirs=("engine/decode", "r11/fusion", "r11/heat"),
        needs_wavecpu=True,
        link_libs=("pthread",),
        install_main=("vllm_sm80/distributed/libwarm16.so",),
    ),
    KernelTarget(
        name="select",
        output="libselect.so",
        sources=("r11/pins/selected.cu",),
        include_dirs=("engine/decode", "r11/fusion", "r11/pins"),
        needs_wavecpu=True,
        link_libs=("pthread",),
        install_main=("vllm_sm80/distributed/libselect.so",),
    ),
    KernelTarget(
        name="recent",
        output="librecent.so",
        sources=("r11/img19/traffic19.cu",),
        include_dirs=("engine/decode", "r11/fusion", "r11/pins", "r11/history18", "r11/img19"),
        needs_wavecpu=True,
        needs_pending=True,
        link_libs=("pthread",),
        install_main=("vllm_sm80/distributed/librecent.so",),
        install_runtime=("r11/img19/librecent.so",),
    ),
    KernelTarget(
        name="gather20",
        output="libgather20.so",
        sources=("r11/img19/fan_live.cu",),
        include_dirs=("engine/decode", "r11/fusion", "r11/pins", "r11/history18", "r11/img19"),
        needs_wavecpu=True,
        needs_pending=True,
        link_libs=("pthread",),
        install_main=("vllm_sm80/distributed/libgather20.so",),
        install_runtime=("r11/img19/libgather20.so",),
    ),
    KernelTarget(
        name="combo22",
        output="libcombo22.so",
        sources=("r11/img19/latency22/warmcombo22.cu",),
        include_dirs=("engine/decode", "r11/fusion", "r11/pins", "r11/history18", "r11/img19/latency22"),
        needs_wavecpu=True,
        link_libs=("pthread",),
        install_main=("vllm_sm80/distributed/libcombo22.so",),
        install_runtime=("r11/img19/latency22/libcombo22.so",),
    ),
    KernelTarget(
        name="window26",
        output="libwindow26.so",
        sources=("r11/img19/latency22/window26.cu",),
        include_dirs=("engine/decode", "r11/fusion", "r11/pins", "r11/history18", "r11/img19/latency22"),
        needs_wavecpu=True,
        link_libs=("pthread",),
        install_main=("vllm_sm80/distributed/libwindow26.so",),
        install_runtime=("r11/img19/latency22/libwindow26.so",),
    ),
    KernelTarget(
        name="map22",
        output="libmap22.so",
        sources=("r11/img19/latency22/map22.cu",),
        include_dirs=("r11/img19/latency22",),
        install_main=("vllm_sm80/distributed/libmap22.so",),
        install_runtime=("r11/img19/latency22/libmap22.so",),
    ),
    KernelTarget(
        name="endbus22",
        output="libendbus22.so",
        sources=("r11/img19/latency22/endbus22.cu",),
        include_dirs=("engine/decode", "r11/img19/latency22"),
        needs_wavecpu=True,
        link_libs=("pthread",),
        install_main=("vllm_sm80/distributed/libendbus22.so",),
        install_runtime=("r11/img19/latency22/libendbus22.so",),
    ),
    KernelTarget(
        name="narrow23",
        output="libnarrow23.so",
        sources=("r11/img19/latency22/narrow23.cu",),
        include_dirs=("engine/decode", "r11/img19/latency22"),
        needs_wavecpu=True,
        link_libs=("pthread",),
        install_main=("vllm_sm80/distributed/libnarrow23.so",),
        install_runtime=("r11/img19/latency22/libnarrow23.so",),
    ),
    # --- 3. SM89 MXFP4/MXFP8 Linear, MoE Experts & Router Kernels ---
    KernelTarget(
        name="mx",
        output="libmx.so",
        sources=("engine/linear/mx.cu",),
        install_main=("vllm/model_executor/kernels/linear/mxfp8/libmx.so",),
        install_aux=("vllm/model_executor/kernels/linear/mxfp8/libmx.so",),
    ),
    KernelTarget(
        name="mx9",
        output="libmx9.so",
        sources=("engine/decode/mx9.cu",),
        install_main=("vllm/model_executor/kernels/linear/mxfp8/libmx9.so",),
    ),
    KernelTarget(
        name="short",
        output="libshort.so",
        sources=("engine/decode/short.cu",),
        include_dirs=("engine/decode",),
        extra_flags=("--expt-relaxed-constexpr", "--extended-lambda"),
        needs_torch=True,
        needs_vllm_csrc=True,
        install_main=("vllm/model_executor/layers/fused_moe/experts/libshort.so",),
    ),
    KernelTarget(
        name="joint",
        output="libjoint.so",
        sources=("r11/fusion/joint.cu",),
        include_dirs=("engine/decode", "r11/fusion"),
        needs_wavecpu=True,
        link_libs=("pthread",),
        install_main=("vllm/model_executor/layers/fused_moe/libjoint.so",),
    ),
    KernelTarget(
        name="direct",
        output="libdirect.so",
        sources=("r11/mat/direct.cu",),
        include_dirs=("r11/mat",),
        install_main=("vllm/model_executor/layers/fused_moe/router/libdirect.so",),
    ),
    KernelTarget(
        name="attach24",
        output="libattach24.so",
        sources=("r11/img19/experts22/attach24.cu",),
        include_dirs=("r11/img19/experts22",),
        install_main=("vllm/model_executor/layers/fused_moe/experts/libattach24.so",),
        install_runtime=("r11/img19/experts22/libattach24.so",),
    ),
    KernelTarget(
        name="down22",
        output="libdown22.so",
        sources=("r11/img19/experts22/down22.cu",),
        include_dirs=("r11/img19/experts22",),
        install_main=("vllm_sm80/distributed/libdown22.so",),
        install_runtime=("r11/img19/experts22/libdown22.so",),
    ),
    KernelTarget(
        name="enddown22",
        output="libenddown22.so",
        sources=("r11/img19/experts22/enddown22.cu",),
        include_dirs=("r11/img19/experts22",),
        install_main=("vllm_sm80/distributed/libenddown22.so",),
        install_runtime=("r11/img19/experts22/libenddown22.so",),
    ),
    KernelTarget(
        name="scaledown24",
        output="libscaledown24.so",
        sources=("r11/img19/experts22/scaledown24.cu",),
        include_dirs=("r11/img19/experts22",),
        install_main=("vllm_sm80/distributed/libscaledown24.so",),
        install_runtime=("r11/img19/experts22/libscaledown24.so",),
    ),
    KernelTarget(
        name="scaleend24",
        output="libscaleend24.so",
        sources=("r11/img19/experts22/scaleend24.cu",),
        include_dirs=("r11/img19/experts22",),
        install_main=("vllm_sm80/distributed/libscaleend24.so",),
        install_runtime=("r11/img19/experts22/libscaleend24.so",),
    ),
    KernelTarget(
        name="emit46",
        output="libemit46.so",
        sources=("r11/img19/experts22/emit46.cu",),
        include_dirs=("r11/img19/experts22",),
        install_runtime=("r11/img19/experts22/libemit46.so",),
    ),
    # --- 4. DeepSeek-V4.1 Attention, Compact wo_a, mHC Fusion & Timing ---
    KernelTarget(
        name="attn13",
        output="libattn13.so",
        sources=("r11/attn/reduce.cu",),
        include_dirs=("r11/attn",),
        extra_flags=("--use_fast_math",),
        needs_flashinfer=True,
        install_main=("vllm/models/deepseek_v4_1/nvidia/libattn13.so",),
    ),
    KernelTarget(
        name="mat14",
        output="libmat14.so",
        sources=("r11/mat/material.cu",),
        include_dirs=("r11/mat",),
        install_main=("vllm/models/deepseek_v4_1/nvidia/libmat14.so",),
    ),
    KernelTarget(
        name="late9",
        output="liblate9.so",
        sources=("engine/decode/late9.cu",),
        install_main=("vllm/models/deepseek_v4_1/nvidia/liblate9.so",),
    ),
    KernelTarget(
        name="order10",
        output="liborder10.so",
        sources=("engine/decode/localorder10.cu",),
        install_main=("vllm/models/deepseek_v4_1/nvidia/liborder10.so",),
    ),
    KernelTarget(
        name="quick17",
        output="libquick17.so",
        sources=("r11/mix17/quick.cu",),
        install_main=("vllm/models/deepseek_v4_1/nvidia/libquick17.so",),
    ),
    KernelTarget(
        name="touch17",
        output="libtouch17.so",
        sources=("r11/next17/touch.cu",),
        install_main=("vllm/models/deepseek_v4_1/nvidia/libtouch17.so",),
    ),
    KernelTarget(
        name="thin",
        output="libthin.so",
        sources=("engine/decode/thin.cu",),
        install_main=("vllm/models/deepseek_v4_1/libthin.so",),
    ),
    KernelTarget(
        name="blade",
        output="libblade.so",
        sources=("engine/decode/blade.cu",),
        install_main=("vllm/libblade.so",),
    ),
    KernelTarget(
        name="single27",
        output="libsingle27.so",
        sources=("r11/img19/index25/single27.cu",),
        include_dirs=("r11/img19/index25",),
        install_main=("vllm/v1/attention/backends/mla/libsingle27.so",),
        install_runtime=("r11/img19/index25/libsingle27.so",),
    ),
    # --- 5. Lossless 13-Bit LM Head, DSpark Markov & Fast Block Verifier ---
    KernelTarget(
        name="h15",
        output="libh15.so",
        sources=("r11/vocab/runtime.cu",),
        include_dirs=("r11/mat", "r11/vocab"),
        install_main=("vllm/v1/worker/gpu/spec_decode/libh15.so",),
    ),
    KernelTarget(
        name="p102mark",
        output="libp102mark.so",
        sources=("engine/draft/mark.cu",),
        install_main=("vllm/v1/worker/gpu/spec_decode/dspark/libp102mark.so",),
        install_aux=("vllm/v1/worker/gpu/spec_decode/dspark/libp102mark.so",),
    ),
    KernelTarget(
        name="pick14",
        output="libpick14.so",
        sources=("r11/win/choose.cu",),
        install_main=("vllm/v1/worker/gpu/spec_decode/libpick14.so",),
    ),
    KernelTarget(
        name="full",
        output="libfull.so",
        sources=("engine/decode/full.cu",),
        install_main=("vllm/v1/worker/gpu/spec_decode/libfull.so",),
    ),
    KernelTarget(
        name="cap",
        output="libcap.so",
        sources=("r11/cap/tail.cu",),
        install_main=("vllm/v1/worker/gpu/spec_decode/libcap.so",),
    ),
    KernelTarget(
        name="proj",
        output="libproj.so",
        sources=("engine/decode/projection.cu",),
        install_main=("vllm/v1/worker/gpu/spec_decode/libproj.so",),
    ),
    KernelTarget(
        name="choose12",
        output="libchoose12.so",
        sources=("r11/next/choose12.cpp",),
        compiler="g++",
        install_main=("vllm/v1/worker/gpu/spec_decode/libchoose12.so",),
    ),
    # --- 6. Dual-Side 1M Prefill Specialized Tiles & Indexer Kernels (R344 -> R530) ---
    KernelTarget(
        name="mixed525",
        output="libmixed525.so",
        sources=("r11/img19/route418/mixed525.cu",),
        include_dirs=("r11/img19/route418", "r11/img19/route310"),
        extra_flags=("--use_fast_math",),
        needs_flashinfer=True,
        install_runtime=(
            "r11/img19/route418/libmixed525.so",
            "r11/img19/route347/libmixed525.so",
        ),
    ),
    KernelTarget(
        name="read522",
        output="libread522.so",
        sources=("r11/img19/route418/read521.cu",),
        include_dirs=("r11/img19/route418",),
        extra_flags=("--use_fast_math",),
        needs_flashinfer=True,
        install_runtime=("r11/img19/route418/libread522.so",),
    ),
    KernelTarget(
        name="mixed328",
        output="libmixed328.so",
        sources=("r11/img19/route310/mixed328.cu",),
        include_dirs=("r11/img19/route310",),
        extra_flags=("--use_fast_math",),
        needs_flashinfer=True,
        install_runtime=("r11/img19/route310/libmixed328.so",),
    ),
    KernelTarget(
        name="bulk339",
        output="libbulk339.so",
        sources=("r11/img19/route310/bulk339.cu",),
        include_dirs=("r11/img19/route310",),
        install_runtime=("r11/img19/route310/libbulk339.so",),
    ),
    KernelTarget(
        name="score389",
        output="libscore389.so",
        sources=("r11/img19/route347/score389.cu",),
        include_dirs=("r11/img19/route347",),
        install_runtime=("r11/img19/route347/libscore389.so",),
    ),
    KernelTarget(
        name="pair391",
        output="libpair391.so",
        sources=("r11/img19/route347/pair391.cu",),
        include_dirs=("r11/img19/route347",),
        install_runtime=("r11/img19/route347/libpair391.so",),
    ),
    KernelTarget(
        name="candidate25",
        output="libcandidate25.so",
        sources=("r11/img19/index25/candidate25.cu",),
        include_dirs=("r11/img19/index25",),
        install_main=("vllm/model_executor/kernels/attention/dsa/libcandidate25.so",),
        install_runtime=("r11/img19/index25/libcandidate25.so",),
    ),
    KernelTarget(
        name="matrix25",
        output="libmatrix25.so",
        sources=("r11/img19/index25/matrix25.cu",),
        include_dirs=("r11/img19/index25",),
        install_main=("vllm/model_executor/kernels/attention/dsa/libmatrix25.so",),
        install_runtime=("r11/img19/index25/libmatrix25.so",),
    ),
    KernelTarget(
        name="matrix29",
        output="libmatrix29.so",
        sources=("r11/img19/index25/matrix29.cu",),
        include_dirs=("r11/img19/index25",),
        install_main=("vllm/model_executor/kernels/attention/dsa/libmatrix29.so",),
        install_runtime=("r11/img19/index25/libmatrix29.so",),
    ),
    KernelTarget(
        name="prefill25",
        output="libprefill25.so",
        sources=("r11/img19/index25/prefill25.cu",),
        include_dirs=("r11/img19/index25",),
        install_main=("vllm/model_executor/kernels/attention/dsa/libprefill25.so",),
        install_runtime=("r11/img19/index25/libprefill25.so",),
    ),
    KernelTarget(
        name="embed29",
        output="libembed29.so",
        sources=("r11/img19/index25/embed29.cu",),
        include_dirs=("r11/img19/index25",),
        install_main=("vllm/libembed29.so",),
        install_runtime=("r11/img19/index25/libembed29.so",),
    ),
    KernelTarget(
        name="window270",
        output="libwindow270.so",
        sources=("r11/img19/index25/window270.cu",),
        include_dirs=("r11/img19/index25",),
        install_runtime=("r11/img19/index25/libwindow270.so",),
    ),
    KernelTarget(
        name="window287",
        output="libwindow287.so",
        sources=("r11/img19/index25/window287.cu",),
        include_dirs=("r11/img19/index25",),
        install_runtime=("r11/img19/index25/libwindow287.so",),
    ),
    KernelTarget(
        name="window294",
        output="libwindow294.so",
        sources=("r11/img19/index25/window294.cu",),
        include_dirs=("r11/img19/index25",),
        install_runtime=("r11/img19/index25/libwindow294.so",),
    ),
    KernelTarget(
        name="history26",
        output="libhistory26.so",
        sources=("r11/img19/index25/history26.cu",),
        include_dirs=("r11/img19/index25",),
        install_main=("vllm_sm80/distributed/libhistory26.so",),
        install_runtime=("r11/img19/index25/libhistory26.so",),
    ),
    # --- 7. Extended R418 / Route80 / Vision / Quant Runtime Kernels ---
    KernelTarget(
        name="planes513",
        output="libplanes513.so",
        sources=("r11/img19/route418/planes513.cu",),
        tier="extended",
        include_dirs=("r11/img19/route418", "r11/mat"),
        install_runtime=("r11/img19/route418/libplanes513.so",),
    ),
    KernelTarget(
        name="route518",
        output="libroute518.so",
        sources=("r11/img19/route418/route518.cu",),
        tier="extended",
        include_dirs=("r11/img19/route418",),
        install_runtime=("r11/img19/route418/libroute518.so",),
    ),
    KernelTarget(
        name="read450",
        output="libread450.so",
        sources=("r11/img19/route418/read450.cu",),
        tier="extended",
        include_dirs=("r11/img19/route418",),
        install_runtime=("r11/img19/route418/libread450.so",),
    ),
    KernelTarget(
        name="read469",
        output="libread469.so",
        sources=("r11/img19/route418/read469.cu",),
        tier="extended",
        include_dirs=("r11/img19/route418",),
        install_runtime=("r11/img19/route418/libread469.so",),
    ),
    KernelTarget(
        name="side492",
        output="libside492.so",
        sources=("r11/img19/route418/side492.cu",),
        tier="extended",
        include_dirs=("r11/img19/route418",),
        install_runtime=("r11/img19/route418/libside492.so",),
    ),
    KernelTarget(
        name="order446",
        output="liborder446.so",
        sources=("r11/img19/route418/order446.cu",),
        tier="extended",
        include_dirs=("r11/img19/route418",),
        install_runtime=("r11/img19/route418/liborder446.so",),
    ),
    KernelTarget(
        name="range68",
        output="librange68.so",
        sources=("r11/img19/dense68/range68.cu",),
        tier="extended",
        include_dirs=("r11/img19/dense68",),
        install_runtime=("r11/img19/dense68/librange68.so",),
    ),
    KernelTarget(
        name="quant24",
        output="libquant24.so",
        sources=("r11/img19/cross24/quant24.cu",),
        tier="extended",
        include_dirs=("r11/img19/cross24",),
        install_main=("vllm_sm80/distributed/libquant24.so",),
        install_runtime=("r11/img19/cross24/libquant24.so",),
    ),
    KernelTarget(
        name="curve24",
        output="libcurve24.so",
        sources=("r11/img19/narrow23/curve24.cu",),
        tier="extended",
        include_dirs=("r11/img19/narrow23",),
        install_main=("vllm_sm80/distributed/libcurve24.so",),
        install_runtime=("r11/img19/narrow23/libcurve24.so",),
    ),
    KernelTarget(
        name="policy24",
        output="libpolicy24.so",
        sources=("r11/img19/narrow23/policy24.cpp",),
        tier="extended",
        compiler="g++",
        include_dirs=("r11/img19/narrow23",),
        install_main=("vllm_sm80/distributed/libpolicy24.so",),
        install_runtime=("r11/img19/narrow23/libpolicy24.so",),
    ),
    KernelTarget(
        name="choose48",
        output="libchoose48.so",
        sources=("r11/img19/index25/choose48.cu",),
        tier="extended",
        include_dirs=("r11/img19/index25",),
        install_runtime=("r11/img19/index25/libchoose48.so",),
    ),
    KernelTarget(
        name="convert261",
        output="libconvert261.so",
        sources=("r11/img19/index25/convert261.cu",),
        tier="extended",
        include_dirs=("r11/img19/index25",),
        install_runtime=("r11/img19/index25/libconvert261.so",),
    ),
    KernelTarget(
        name="embed274",
        output="libembed274.so",
        sources=("r11/img19/index25/embed274.cu",),
        tier="extended",
        include_dirs=("r11/img19/index25",),
        install_runtime=("r11/img19/index25/libembed274.so",),
    ),
    KernelTarget(
        name="exchange291",
        output="libexchange291.so",
        sources=("r11/img19/index25/exchange291.cu",),
        tier="extended",
        include_dirs=("r11/img19/index25",),
        install_runtime=("r11/img19/index25/libexchange291.so",),
    ),
    KernelTarget(
        name="photo53",
        output="libphoto53.so",
        sources=("r11/img19/index25/photo53.cu",),
        tier="extended",
        include_dirs=("r11/img19/index25",),
        install_runtime=("r11/img19/index25/libphoto53.so",),
    ),
    KernelTarget(
        name="align200",
        output="libalign200.so",
        sources=("r11/img19/route80/align200.cu",),
        tier="extended",
        include_dirs=("r11/img19/route80",),
        install_runtime=("r11/img19/route80/libalign200.so",),
    ),
    KernelTarget(
        name="extra85",
        output="libextra85.so",
        sources=("r11/img19/route80/extra85.cu",),
        tier="extended",
        include_dirs=("r11/img19/route80",),
        install_runtime=("r11/img19/route80/libextra85.so",),
    ),
    KernelTarget(
        name="forecast80",
        output="libforecast80.so",
        sources=("r11/img19/route80/forecast80.cu",),
        tier="extended",
        include_dirs=("r11/img19/route80",),
        install_runtime=("r11/img19/route80/libforecast80.so",),
    ),
    KernelTarget(
        name="prefetch164",
        output="libprefetch164.so",
        sources=("r11/img19/route80/prefetch164.cu",),
        tier="extended",
        include_dirs=("r11/img19/route80",),
        install_runtime=("r11/img19/route80/libprefetch164.so",),
    ),
    KernelTarget(
        name="prewarm235b",
        output="libprewarm235b.so",
        sources=("r11/img19/route80/prewarm235b.cu",),
        tier="extended",
        include_dirs=("r11/img19/route80",),
        install_runtime=("r11/img19/route80/libprewarm235b.so",),
    ),
    KernelTarget(
        name="raw177",
        output="libraw177.so",
        sources=("r11/img19/route80/raw177.cu",),
        tier="extended",
        include_dirs=("r11/img19/route80",),
        install_runtime=("r11/img19/route80/libraw177.so",),
    ),
    KernelTarget(
        name="spot191",
        output="libspot191.so",
        sources=("r11/img19/route80/spot191.cu",),
        tier="extended",
        include_dirs=("r11/img19/route80",),
        install_runtime=("r11/img19/route80/libspot191.so",),
    ),
    KernelTarget(
        name="stage116",
        output="libstage116.so",
        sources=("r11/img19/route80/stage116.cu",),
        tier="extended",
        include_dirs=("r11/img19/route80",),
        install_runtime=("r11/img19/route80/libstage116.so",),
    ),
    KernelTarget(
        name="beam148",
        output="libbeam148.so",
        sources=("r11/img19/latency22/beam148.cu",),
        tier="extended",
        include_dirs=("engine/decode", "r11/img19/latency22"),
        needs_wavecpu=True,
        link_libs=("pthread",),
        install_runtime=("r11/img19/latency22/libbeam148.so",),
    ),
    KernelTarget(
        name="direct193",
        output="libdirect193.so",
        sources=("r11/img19/latency22/direct193.cu",),
        tier="extended",
        include_dirs=("engine/decode", "r11/img19/latency22"),
        needs_wavecpu=True,
        link_libs=("pthread",),
        install_runtime=("r11/img19/latency22/libdirect193.so",),
    ),
    KernelTarget(
        name="direct201",
        output="libdirect201.so",
        sources=("r11/img19/latency22/direct201.cu",),
        tier="extended",
        include_dirs=("engine/decode", "r11/img19/latency22"),
        needs_wavecpu=True,
        link_libs=("pthread",),
        install_runtime=("r11/img19/latency22/libdirect201.so",),
    ),
    KernelTarget(
        name="fused192",
        output="libfused192.so",
        sources=("r11/img19/latency22/fused192.cu",),
        tier="extended",
        include_dirs=("engine/decode", "r11/img19/latency22"),
        needs_wavecpu=True,
        link_libs=("pthread",),
        install_runtime=("r11/img19/latency22/libfused192.so",),
    ),
    KernelTarget(
        name="relay57",
        output="librelay57.so",
        sources=("r11/img19/latency22/relay57.cu",),
        tier="extended",
        include_dirs=("engine/decode", "r11/img19/latency22"),
        needs_wavecpu=True,
        link_libs=("pthread",),
        install_runtime=("r11/img19/latency22/librelay57.so",),
    ),
    KernelTarget(
        name="relay71",
        output="librelay71.so",
        sources=("r11/img19/latency22/relay71.cu",),
        tier="extended",
        include_dirs=("engine/decode", "r11/img19/latency22"),
        needs_wavecpu=True,
        link_libs=("pthread",),
        install_runtime=("r11/img19/latency22/librelay71.so",),
    ),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def autodetect_python_pkg_include(pkg: str, subpath: str) -> str | None:
    try:
        out = subprocess.check_output(
            [
                sys.executable,
                "-c",
                f"import {pkg}, pathlib; print(pathlib.Path({pkg}.__file__).resolve().parent / {subpath!r})",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out if out and Path(out).is_dir() else None
    except Exception:
        return None


def find_compiler(explicit: str | None, default_name: str, extra_paths: Sequence[str]) -> str:
    if explicit:
        return explicit
    found = shutil.which(default_name)
    if found:
        return found
    for candidate in extra_paths:
        if Path(candidate).is_file():
            return candidate
    return default_name


def run_cmd(cmd: list[str], dry_run: bool) -> None:
    if dry_run:
        print("  [dry-run]", " ".join(cmd))
        return
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )


def build_shared_objects(
    nvcc: str,
    cxx: str,
    arch: str,
    cpu_arch: str,
    build_dir: Path,
    dry_run: bool,
) -> dict[str, Path]:
    """Compile common reusable object files (wavecpu.o, pending.o)."""
    objs: dict[str, Path] = {}
    obj_dir = build_dir / "obj"
    if not dry_run:
        obj_dir.mkdir(parents=True, exist_ok=True)

    # 1. wavecpu.o: deterministic FP32 host AVX2 reducer shared by AllReduce/L2 prefetch kernels
    wave_src = SRC_ROOT / "engine/decode/wave.cpp"
    wave_obj = obj_dir / "wavecpu.o"
    if wave_src.is_file():
        cmd = [
            cxx,
            "-std=c++17",
            "-O3",
            "-fPIC",
            f"-march={cpu_arch}",
            "-ffp-contract=off",
            "-fno-fast-math",
            "-fno-associative-math",
            "-I",
            str(SRC_ROOT / "engine/decode"),
            "-c",
            str(wave_src),
            "-o",
            str(wave_obj),
        ]
        if dry_run or not wave_obj.exists() or wave_src.stat().st_mtime > wave_obj.stat().st_mtime:
            run_cmd(cmd, dry_run)
        objs["wavecpu"] = wave_obj

    # 2. pending.o: online MoE expert history ring
    pending_src = SRC_ROOT / "r11/history18/pending.cu"
    pending_obj = obj_dir / "pending.o"
    if pending_src.is_file():
        cmd = [
            nvcc,
            f"-arch={arch}",
            "-O3",
            "-std=c++17",
            "-Xcompiler=-fPIC",
            "-I",
            str(SRC_ROOT / "engine/decode"),
            "-I",
            str(SRC_ROOT / "r11/fusion"),
            "-I",
            str(SRC_ROOT / "r11/pins"),
            "-I",
            str(SRC_ROOT / "r11/history18"),
            "-c",
            str(pending_src),
            "-o",
            str(pending_obj),
        ]
        if dry_run or not pending_obj.exists() or pending_src.stat().st_mtime > pending_obj.stat().st_mtime:
            run_cmd(cmd, dry_run)
        objs["pending"] = pending_obj

    return objs


def build_one(
    target: KernelTarget,
    *,
    nvcc: str,
    cxx: str,
    arch: str,
    cpu_arch: str,
    build_dir: Path,
    shared_objs: dict[str, Path],
    torch_inc: str | None,
    vllm_csrc: str | None,
    flashinfer_inc: str | None,
    force: bool,
    dry_run: bool,
) -> tuple[KernelTarget, Path | None, str]:
    # Verify all sources exist
    abs_sources = [SRC_ROOT / s for s in target.sources]
    missing = [str(s) for s in abs_sources if not s.is_file()]
    if missing:
        return target, None, f"MISSING_SOURCE: {', '.join(missing)}"

    # Check optional external include requirements
    extra_inc: list[str] = [str(SRC_ROOT / d) for d in target.include_dirs]
    if target.needs_torch:
        if not torch_inc:
            return target, None, "SKIPPED: needs --torch-include (PyTorch headers not found)"
        extra_inc.append(torch_inc)
    if target.needs_vllm_csrc:
        if not vllm_csrc:
            return target, None, "SKIPPED: needs --vllm-csrc (upstream vLLM csrc/ directory)"
        extra_inc.append(vllm_csrc)
    if target.needs_flashinfer:
        if not flashinfer_inc:
            return target, None, "SKIPPED: needs --flashinfer-include (FlashInfer attention headers)"
        extra_inc.append(flashinfer_inc)

    out_dir = build_dir / "lib"
    obj_dir = build_dir / "obj" / target.name
    out_so = out_dir / target.output
    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        obj_dir.mkdir(parents=True, exist_ok=True)

    # Skip if up-to-date
    if not force and not dry_run and out_so.is_file():
        newest_src = max(s.stat().st_mtime for s in abs_sources)
        if out_so.stat().st_mtime >= newest_src:
            return target, out_so, "UP_TO_DATE"

    inc_flags: list[str] = []
    for inc in extra_inc:
        inc_flags.extend(["-I", inc])

    link_flags = [f"-l{lib}" for lib in target.link_libs]
    extra_objs: list[str] = []
    if target.needs_wavecpu and "wavecpu" in shared_objs:
        extra_objs.append(str(shared_objs["wavecpu"]))
    if target.needs_pending and "pending" in shared_objs:
        extra_objs.append(str(shared_objs["pending"]))

    try:
        if target.compiler == "g++":
            cmd = [
                cxx,
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                f"-march={cpu_arch}",
                "-ffp-contract=off",
                *inc_flags,
                *target.extra_flags,
                *[str(s) for s in abs_sources],
                *extra_objs,
                "-o",
                str(out_so),
                *link_flags,
            ]
            run_cmd(cmd, dry_run)
        elif target.compiler == "mixed":
            objs: list[str] = []
            for src in abs_sources:
                obj = obj_dir / (src.stem + ".o")
                if src.suffix == ".cpp":
                    c_cmd = [
                        cxx,
                        "-std=c++17",
                        "-O3",
                        "-fPIC",
                        "-pthread",
                        f"-march={cpu_arch}",
                        "-ffp-contract=off",
                        *inc_flags,
                        "-c",
                        str(src),
                        "-o",
                        str(obj),
                    ]
                else:
                    c_cmd = [
                        nvcc,
                        f"-arch={arch}",
                        "-O3",
                        "-std=c++17",
                        "-Xcompiler=-fPIC",
                        *inc_flags,
                        *target.extra_flags,
                        "-c",
                        str(src),
                        "-o",
                        str(obj),
                    ]
                run_cmd(c_cmd, dry_run)
                objs.append(str(obj))
            l_cmd = [
                nvcc,
                f"-arch={arch}",
                "-O3",
                "-std=c++17",
                "-Xcompiler=-fPIC",
                "--shared",
                *objs,
                *extra_objs,
                "-o",
                str(out_so),
                *link_flags,
            ]
            run_cmd(l_cmd, dry_run)
        else:
            cmd = [
                nvcc,
                f"-arch={arch}",
                "-O3",
                "-std=c++17",
                "-Xcompiler=-fPIC",
                "--shared",
                *inc_flags,
                *target.extra_flags,
                *[str(s) for s in abs_sources],
                *extra_objs,
                "-o",
                str(out_so),
                *link_flags,
            ]
            run_cmd(cmd, dry_run)
    except Exception as exc:
        return target, None, f"ERROR: {exc}"

    return target, out_so, "BUILT"


def install_artifact(src: Path, dest: Path, dry_run: bool) -> None:
    if dry_run:
        print(f"  [dry-run] install {src.name} -> {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".so.tmp")
    shutil.copy2(src, tmp)
    os.chmod(tmp, 0o644)
    os.replace(tmp, dest)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build and install ultrafast-deepseek custom CUDA/C++ kernels from source."
    )
    parser.add_argument("--arch", default=os.environ.get("CUDA_ARCH", "sm_89"), help="CUDA SM architecture (default: sm_89)")
    parser.add_argument("--cpu-arch", default=os.environ.get("CPU_ARCH", "native"), help="Host g++ -march value (default: native)")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4), help="Parallel compile jobs")
    parser.add_argument("--build-dir", type=Path, default=REPO_ROOT / "kernels" / "build", help="Scratch build output directory")
    parser.add_argument("--install-main", type=Path, default=None, help="Install Main TP8 .so files into this vLLM tree")
    parser.add_argument("--install-aux", type=Path, default=None, help="Install Auxiliary TP2 .so files into this vLLM tree")
    parser.add_argument("--runtime-dir", type=Path, default=None, help="Install runtime r11/img19 .so files into ULTRAFAST_RUNTIME_DIR")
    parser.add_argument("--torch-include", default=None, help="Path to torch/include (auto-detected if omitted)")
    parser.add_argument("--vllm-csrc", default=None, help="Path to upstream vLLM csrc/ directory (needed for libshort.so)")
    parser.add_argument("--flashinfer-include", default=None, help="Path to flashinfer/data/include/flashinfer/attention")
    parser.add_argument("--nvcc", default=None, help="Explicit path to nvcc")
    parser.add_argument("--cxx", default=None, help="Explicit path to g++")
    parser.add_argument("--core-only", action="store_true", help="Build only core tier targets")
    parser.add_argument("--only", nargs="*", default=None, help="Build only named targets")
    parser.add_argument("--force", action="store_true", help="Rebuild even if output .so is up to date")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without compiling")
    parser.add_argument("--list", action="store_true", help="List all build targets and verify source files exist")
    args = parser.parse_args()

    selected = list(TARGETS)
    if args.core_only:
        selected = [t for t in selected if t.tier == "core"]
    if args.only:
        wanted = set(args.only)
        selected = [t for t in selected if t.name in wanted or t.output in wanted]
        unknown = wanted - {t.name for t in selected} - {t.output for t in selected}
        if unknown:
            print(f"ERROR: unknown targets: {', '.join(sorted(unknown))}", file=sys.stderr)
            return 2

    if args.list:
        missing_count = 0
        print(f"{'TARGET':16s} {'TIER':9s} {'OUTPUT':20s} {'STATUS':8s} SOURCES")
        for t in selected:
            ok = all((SRC_ROOT / s).is_file() for s in t.sources)
            if not ok:
                missing_count += 1
            status = "OK" if ok else "MISSING"
            print(f"{t.name:16s} {t.tier:9s} {t.output:20s} {status:8s} {', '.join(t.sources)}")
        print(f"\nTotal targets: {len(selected)} (core={sum(t.tier=='core' for t in selected)}, extended={sum(t.tier=='extended' for t in selected)}, missing_sources={missing_count})")
        return 1 if missing_count else 0

    nvcc = find_compiler(args.nvcc, "nvcc", ["/usr/local/cuda/bin/nvcc", "/usr/local/cuda-12.9/bin/nvcc"])
    cxx = find_compiler(args.cxx, "g++", ["/usr/bin/g++"])
    torch_inc = args.torch_include or autodetect_python_pkg_include("torch", "include")
    flashinfer_inc = args.flashinfer_include or autodetect_python_pkg_include(
        "flashinfer", "data/include/flashinfer/attention"
    )
    vllm_csrc = args.vllm_csrc
    if not vllm_csrc and args.install_main and (args.install_main / "csrc").is_dir():
        vllm_csrc = str(args.install_main / "csrc")

    print(f"Building {len(selected)} targets (arch={args.arch}, cpu_arch={args.cpu_arch}, jobs={args.jobs})")
    print(f"  nvcc={nvcc}  g++={cxx}")
    print(f"  torch_include={torch_inc or '(not found)'}")
    print(f"  flashinfer_include={flashinfer_inc or '(not found)'}")
    print(f"  vllm_csrc={vllm_csrc or '(not found)'}")

    shared_objs = build_shared_objects(nvcc, cxx, args.arch, args.cpu_arch, args.build_dir, args.dry_run)

    built_manifest: dict[str, dict[str, object]] = {}
    counts = {"BUILT": 0, "UP_TO_DATE": 0, "SKIPPED": 0, "ERROR": 0}
    errors: list[tuple[str, str]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futs = [
            pool.submit(
                build_one,
                t,
                nvcc=nvcc,
                cxx=cxx,
                arch=args.arch,
                cpu_arch=args.cpu_arch,
                build_dir=args.build_dir,
                shared_objs=shared_objs,
                torch_inc=torch_inc,
                vllm_csrc=vllm_csrc,
                flashinfer_inc=flashinfer_inc,
                force=args.force,
                dry_run=args.dry_run,
            )
            for t in selected
        ]
        for fut in concurrent.futures.as_completed(futs):
            target, out_so, status = fut.result()
            tag = status.split(":", 1)[0]
            counts[tag if tag in counts else "ERROR"] += 1
            print(f"  [{tag:10s}] {target.name:16s} -> {target.output}")
            if tag in ("ERROR", "MISSING_SOURCE"):
                errors.append((target.name, status))
                continue
            if out_so is None:
                continue

            installed: list[str] = []
            if args.install_main:
                for rel in target.install_main:
                    dest = args.install_main / rel
                    install_artifact(out_so, dest, args.dry_run)
                    installed.append(str(dest))
            if args.install_aux:
                for rel in target.install_aux:
                    dest = args.install_aux / rel
                    install_artifact(out_so, dest, args.dry_run)
                    installed.append(str(dest))
            if args.runtime_dir:
                for rel in target.install_runtime:
                    dest = args.runtime_dir / rel
                    install_artifact(out_so, dest, args.dry_run)
                    installed.append(str(dest))

            if not args.dry_run and out_so.is_file():
                built_manifest[target.output] = {
                    "target": target.name,
                    "tier": target.tier,
                    "sha256": sha256_file(out_so),
                    "path": str(out_so),
                    "installed": installed,
                }

    if not args.dry_run:
        args.build_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = args.build_dir / "built_manifest.json"
        manifest_path.write_text(json.dumps(built_manifest, indent=2, sort_keys=True) + "\n")
        print(f"\nWrote build manifest: {manifest_path}")

    print(
        f"\nSummary: built={counts['BUILT']} up_to_date={counts['UP_TO_DATE']} "
        f"skipped={counts['SKIPPED']} errors={counts['ERROR']}"
    )
    if errors:
        print("\nBuild failures:", file=sys.stderr)
        for name, msg in errors:
            print(f"  - {name}: {msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
