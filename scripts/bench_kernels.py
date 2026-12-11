#!/usr/bin/env python3
"""Triton kernel correctness + speedup bench.

Two bench suites:
  1. kernels/triton/benchmarks/bench_all.py
       — TGL wrappers (Linear, Conv1d, Conv2d, PointwiseConv2d) vs nn.Module
         + ReLU equivalents. Measures fwd time, bwd time, peak mem.
  2. kernels/triton/benchmarks/bench_vs_pytorch_tgl.py
       — Triton fused TGL vs hand-written PyTorch TGL fallback.

Outputs:
  --results-dir/triton_bench_all.log
  --results-dir/triton_bench_vs_pytorch.log
  --results-dir/triton_bench_summary.json   (parsed timings)

Usage:
    pixi run repro-kernels                                  # default
    pixi run repro-kernels -- --results-dir /path/to/out    # custom dir
    pixi run repro-kernels -- --skip-bench-all              # only bench_vs_pytorch
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

THIS = Path(__file__).resolve().parent
SUBMISSION_ROOT = THIS.parent


def banner(s: str) -> None:
    print()
    print("=" * 78)
    print(f"  {s}")
    print("=" * 78)


def run(cmd: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"  $ {' '.join(cmd)}")
    print(f"  -> log: {log_path}")
    t0 = time.time()
    with log_path.open("w") as logf:
        proc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT,
                              cwd=SUBMISSION_ROOT, timeout=2 * 3600)
    dt = time.time() - t0
    print(f"  -> rc={proc.returncode} in {dt:.0f}s")
    return proc.returncode


def parse_bench_all(log_path: Path) -> list[dict]:
    """Parse the 'name | base:Xms tgl:Yms speedup:Zx mem...' lines from bench_all.py."""
    rows: list[dict] = []
    pat = re.compile(
        r"^\s*(\S.*?)\s+base:\s*([\d.]+)ms\s+tgl:\s*([\d.]+)ms\s+speedup:\s*([\d.]+)x\s+"
        r"mem_base:\s*([\d.]+)MB\s+mem_tgl:\s*([\d.]+)MB\s+saved:\s*([+\-\d.]+)MB"
    )
    for line in log_path.read_text().splitlines():
        m = pat.search(line)
        if m:
            rows.append({
                "case": m.group(1).strip(),
                "base_ms": float(m.group(2)),
                "tgl_ms": float(m.group(3)),
                "speedup_x": float(m.group(4)),
                "mem_base_MB": float(m.group(5)),
                "mem_tgl_MB": float(m.group(6)),
                "mem_saved_MB": float(m.group(7)),
            })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--skip-bench-all", action="store_true")
    ap.add_argument("--skip-bench-vs-pytorch", action="store_true")
    args = ap.parse_args()

    if args.results_dir is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.results_dir = SUBMISSION_ROOT / "repro_outputs" / "kernel_bench" / ts
    out = args.results_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    summary = {"started": datetime.now().isoformat(), "results": {}}

    # GPU preflight
    import torch
    if not torch.cuda.is_available():
        msg = "CUDA not available — Triton kernels need GPU. Skipping all benches."
        print(msg)
        summary["status"] = "SKIPPED"
        summary["reason"] = msg
        (out / "triton_bench_summary.json").write_text(json.dumps(summary, indent=2))
        return 0

    free, total = torch.cuda.mem_get_info()
    print(f"GPU: free={free/2**20:.0f} MiB / total={total/2**20:.0f} MiB")
    if free < 2 * 2**30:
        print("  WARNING: less than 2 GiB free; some bench cases may OOM.")

    if not args.skip_bench_all:
        banner("kernels/triton/benchmarks/bench_all.py")
        log = out / "triton_bench_all.log"
        rc = run([sys.executable, "kernels/triton/benchmarks/bench_all.py"], log)
        rows = parse_bench_all(log) if log.exists() else []
        summary["results"]["bench_all"] = {"rc": rc, "log": log.name, "rows": rows,
                                            "n_cases": len(rows)}
        if rows:
            print(f"  parsed {len(rows)} bench cases; speedups range "
                  f"{min(r['speedup_x'] for r in rows):.2f}x to "
                  f"{max(r['speedup_x'] for r in rows):.2f}x")

    if not args.skip_bench_vs_pytorch:
        banner("kernels/triton/benchmarks/bench_vs_pytorch_tgl.py")
        log = out / "triton_bench_vs_pytorch.log"
        rc = run([sys.executable, "kernels/triton/benchmarks/bench_vs_pytorch_tgl.py"], log)
        summary["results"]["bench_vs_pytorch"] = {"rc": rc, "log": log.name}

    summary["finished"] = datetime.now().isoformat()
    (out / "triton_bench_summary.json").write_text(json.dumps(summary, indent=2))
    print()
    print("=" * 78)
    print(f"  Kernel bench results: {out}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
