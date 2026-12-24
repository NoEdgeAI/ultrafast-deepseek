#!/usr/bin/env python3
"""
Apply ultrafast-deepseek R530 patches, Python overlays, mode switches,
policy trigger files, and synchronize compiled `.so` SHA-256 hashes.

Usage:
    python3 scripts/apply_overlay.py \
        --main-vllm /path/to/vllm-main \
        --aux-vllm /path/to/vllm-aux \
        --runtime-dir /path/to/runtime \
        --build-manifest kernels/build/built_manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Policy trigger files expected by R530 runtime modules under $ULTRAFAST_RUNTIME_DIR
RUNTIME_TRIGGER_FILES: dict[str, str] = {
    "r3-policy": "1\n",
    "ygate-policy": "2g\n",
    "r11/img19/raster3_winner": "1\n",
    "r11/img19/tool_winner": "1\n",
    "r11/img19/finish_winner": "1\n",
    "r11/img19/bind_disabled": "0\n",
    "r11/img19/lead_winner": "1\n",
    "r11/img19/vision_hold": "1\n",
    "r11/img19/qhead_winner": "1\n",
    "r11/img19/pack_winner": "1\n",
    "r11/img19/turn_winner": "1\n",
    "r11/img19/mm_bpe": "1\n",
    "r11/img19/reuse_winner": "1\n",
    "r11/img19/modal_winner": "2\n",
    "r11/img19/history_winner": "1\n",
    "r11/img19/fastlong": json.dumps({"enabled": True, "profile": "r530-open"}, indent=2) + "\n",
    "r11/img19/release25_pipe530/ahead": "on\n",
    "r11/img19/release25_pipe530/coordinates": "1\n",
    "r11/img19/release25_pipe530/cross": "on\n",
    "r11/img19/release25_pipe530/queue": "two\n",
    "r11/img19/release25_pipe530/rgb": "8\n",
    "r11/img19/release25_pipe530/visual": "long\n",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def apply_patch(repo_dir: Path, patch_file: Path, dry_run: bool) -> None:
    if not patch_file.is_file():
        raise FileNotFoundError(f"Missing patch: {patch_file}")
    # Check if already applied (reverse check succeeds)
    rev = subprocess.run(
        ["patch", "-p1", "--dry-run", "-R", "-f", "-i", str(patch_file)],
        cwd=repo_dir,
        capture_output=True,
        text=True,
    )
    if rev.returncode == 0:
        print(f"  [patch] Already applied: {patch_file.name} -> {repo_dir}")
        return
    # Dry-run forward apply first
    chk = subprocess.run(
        ["patch", "-p1", "--dry-run", "-f", "-i", str(patch_file)],
        cwd=repo_dir,
        capture_output=True,
        text=True,
    )
    if chk.returncode != 0:
        raise RuntimeError(
            f"Patch {patch_file.name} does not apply cleanly to {repo_dir}.\n"
            f"Ensure upstream base matches yhfgyyf/vllm-deepseek-v4-sm89 (v0.28.1rc1+sm89cu129).\n"
            f"--- patch output ---\n{chk.stdout}\n{chk.stderr}"
        )
    if dry_run:
        print(f"  [dry-run] patch -p1 -i {patch_file.name} in {repo_dir}")
        return
    subprocess.run(
        ["patch", "-p1", "-f", "-i", str(patch_file)],
        cwd=repo_dir,
        check=True,
        capture_output=True,
        text=True,
    )
    print(f"  [patch] Applied: {patch_file.name} -> {repo_dir}")


def copy_tree(src: Path, dst: Path, dry_run: bool, exclude_dirs: tuple[str, ...] = ()) -> int:
    count = 0
    for item in sorted(src.rglob("*")):
        rel = item.relative_to(src)
        if any(part in exclude_dirs or part == "__pycache__" for part in rel.parts):
            continue
        if item.is_file():
            target = dst / rel
            if not dry_run:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, target)
            count += 1
    return count


def materialize_runtime(runtime_dir: Path, dry_run: bool) -> None:
    """Create R530 mode switches, configs, and policy triggers under runtime_dir."""
    modes_json = REPO_ROOT / "configs" / "r530_modes.json"
    modes = json.loads(modes_json.read_text())
    route80_dir = runtime_dir / "r11" / "img19" / "route80"

    if not dry_run:
        route80_dir.mkdir(parents=True, exist_ok=True)
        (runtime_dir / "accelerator").mkdir(mode=0o700, parents=True, exist_ok=True)
        (runtime_dir / "logs").mkdir(parents=True, exist_ok=True)
        (runtime_dir / "diagnostics").mkdir(parents=True, exist_ok=True)

    # 1. Write route80/*.mode switches
    for rel_key, value in modes.items():
        target = (route80_dir / rel_key).resolve()
        if not dry_run:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(f"{value}\n")

    # 2. Write static policy trigger files
    for rel_path, content in RUNTIME_TRIGGER_FILES.items():
        target = runtime_dir / rel_path
        if not dry_run:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)

    # 3. Copy JSON planning tables
    config_copies = [
        ("configs/gpu-plan.json", "engine/decode/gpu-plan.json"),
        ("configs/bus7.json", "engine/decode/bus7.json"),
        ("configs/pipe8.json", "engine/decode/pipe8.json"),
        ("configs/request-mode.json", "r11/stage18/request-mode.json"),
        ("configs/visual21_tiles.json", "r11/img19/visual21_winner"),
    ]
    for src_rel, dst_rel in config_copies:
        src = REPO_ROOT / src_rel
        dst = runtime_dir / dst_rel
        if src.is_file() and not dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    # 4. Copy auxiliary runtime controllers (partial14.py, accelerator.py, etc.)
    aux_rt_src = REPO_ROOT / "overlay" / "aux_tp2" / "runtime"
    if aux_rt_src.is_dir():
        copy_tree(aux_rt_src, runtime_dir / "engine" / "roadmap", dry_run)
        accel_dst = runtime_dir / "engine" / "roadmap" / "accelerator"
        accel_py = runtime_dir / "engine" / "roadmap" / "accelerator.py"
        if not dry_run and accel_py.is_file():
            shutil.copy2(accel_py, accel_dst)
            os.chmod(accel_dst, 0o700)

    print(f"  [runtime] Materialized {len(modes)} R530 mode switches and configs in {runtime_dir}")


def sync_so_hashes(deploy_root: Path, so_hashes: dict[str, str], dry_run: bool) -> int:
    """
    Update pinned SHA-256 digests for locally compiled `.so` libraries inside deployed
    Python overlays while keeping file-ownership (`st_uid`) and permission (`st_mode`)
    integrity checks completely intact.
    """
    if not so_hashes or not deploy_root.is_dir():
        return 0

    hex64_re = re.compile(r"(['\"])([0-9a-f]{64})\1")
    updated_files = 0

    for py_file in sorted(deploy_root.rglob("p102*.py")):
        txt = py_file.read_text(errors="ignore")
        if ".so" not in txt or not hex64_re.search(txt):
            continue
        new_txt = txt
        changed = False
        # Match each lib*.so mentioned in this file to its newly compiled hash
        referenced_sos = sorted(set(re.findall(r"lib[A-Za-z0-9_]+\.so", txt)))
        for so_name in referenced_sos:
            new_sha = so_hashes.get(so_name)
            if not new_sha:
                continue
            # Case A: PIN / map entry: 'libfoo.so': '<64hex>' or ('libfoo.so', 'sym', '<64hex>')
            pat_entry = re.compile(
                rf"({re.escape(so_name)}[^\n]{{0,80}}?['\"])([0-9a-f]{{64}})(['\"])"
            )
            repl_txt, n = pat_entry.subn(rf"\g<1>{new_sha}\g<3>", new_txt)
            if n > 0:
                new_txt = repl_txt
                changed = True
            # Case B: Single-so file with module-level SHA = '<64hex>' or inline hexdigest() != '<64hex>'
            elif len(referenced_sos) == 1:
                pat_sha = re.compile(
                    r"(SHA\s*=\s*['\"]|hexdigest\(\)\s*!=\s*['\"])([0-9a-f]{64})(['\"])"
                )
                repl_txt, n2 = pat_sha.subn(rf"\g<1>{new_sha}\g<3>", new_txt)
                if n2 > 0:
                    new_txt = repl_txt
                    changed = True

        if changed and new_txt != txt:
            if not dry_run:
                py_file.write_text(new_txt)
            updated_files += 1

    return updated_files


def collect_so_hashes(manifest_path: Path | None, search_dirs: list[Path]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    if manifest_path and manifest_path.is_file():
        data = json.loads(manifest_path.read_text())
        for so_name, info in data.items():
            if isinstance(info, dict) and "sha256" in info:
                hashes[so_name] = str(info["sha256"])
    for root in search_dirs:
        if not root or not root.is_dir():
            continue
        for so in root.rglob("lib*.so"):
            if so.is_file() and so.name not in hashes:
                hashes[so.name] = sha256_file(so)
    return hashes


def compile_check(root: Path) -> int:
    errors = 0
    for py_file in sorted(root.rglob("p102*.py")):
        try:
            py_compile.compile(str(py_file), doraise=True)
        except py_compile.PyCompileError as exc:
            print(f"  [ERROR] py_compile failed: {exc}", file=sys.stderr)
            errors += 1
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply ultrafast-deepseek R530 patches, overlays, and configs.")
    parser.add_argument("--main-vllm", type=Path, default=None, help="Path to Main TP8 vLLM source/site-packages root")
    parser.add_argument("--aux-vllm", type=Path, default=None, help="Path to Auxiliary TP2 vLLM source/site-packages root")
    parser.add_argument(
        "--runtime-dir",
        type=Path,
        default=Path(os.environ.get("ULTRAFAST_RUNTIME_DIR", str(Path.home() / "ultrafast-deepseek/runtime"))),
        help="Runtime directory for mode switches, configs, and runtime .so modules",
    )
    parser.add_argument("--build-manifest", type=Path, default=REPO_ROOT / "kernels/build/built_manifest.json", help="Kernel build manifest JSON")
    parser.add_argument("--skip-patch", action="store_true", help="Skip applying unified .patch diffs")
    parser.add_argument("--no-sync-hashes", action="store_true", help="Do not update .so SHA-256 pins in deployed overlays")
    parser.add_argument("--dry-run", action="store_true", help="Show actions without modifying files")
    args = parser.parse_args()

    if not args.main_vllm and not args.aux_vllm and not args.runtime_dir:
        parser.error("Provide at least one of --main-vllm, --aux-vllm, or --runtime-dir")

    # 1. Main TP8
    if args.main_vllm:
        if not args.skip_patch:
            apply_patch(args.main_vllm, REPO_ROOT / "patches/vllm-main-tp8-r530.patch", args.dry_run)
        n = copy_tree(REPO_ROOT / "overlay/main_tp8", args.main_vllm, args.dry_run)
        print(f"  [overlay] Copied {n} Main TP8 files -> {args.main_vllm}")

    # 2. Auxiliary TP2
    if args.aux_vllm:
        if not args.skip_patch:
            apply_patch(args.aux_vllm, REPO_ROOT / "patches/vllm-aux-tp2-tiles528.patch", args.dry_run)
        n = copy_tree(REPO_ROOT / "overlay/aux_tp2", args.aux_vllm, args.dry_run, exclude_dirs=("runtime",))
        print(f"  [overlay] Copied {n} Auxiliary TP2 files -> {args.aux_vllm}")

    # 3. Runtime directory
    if args.runtime_dir:
        materialize_runtime(args.runtime_dir, args.dry_run)

    # 4. Sync compiled .so SHA-256 hashes into deployed overlay copies
    if not args.no_sync_hashes:
        so_hashes = collect_so_hashes(
            args.build_manifest,
            [p for p in (args.main_vllm, args.aux_vllm, args.runtime_dir) if p],
        )
        if so_hashes:
            if args.main_vllm:
                u = sync_so_hashes(args.main_vllm, so_hashes, args.dry_run)
                print(f"  [hashes] Synced compiled .so hashes in {u} Main TP8 overlay files")
            if args.aux_vllm:
                u = sync_so_hashes(args.aux_vllm, so_hashes, args.dry_run)
                print(f"  [hashes] Synced compiled .so hashes in {u} Aux TP2 overlay files")

    # 5. Syntax verify deployed overlays
    if not args.dry_run:
        errs = 0
        if args.main_vllm:
            errs += compile_check(args.main_vllm)
        if args.aux_vllm:
            errs += compile_check(args.aux_vllm)
        if errs:
            return 1
        print("  [verify] py_compile passed with 0 errors.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
