#!/usr/bin/env python3
"""Reproduce ONLY the cells the paper plots in Fig. 3(a) and (b).

Single orchestrator for both panels:

  Panel (a) — ResMLP width scan, CIFAR-10 (21 cells, 300 epochs)
    ReLU         h ∈ {0.25, 0.5, 1, 2, 3, 4}
    TGL_module   h ∈ {0.5, 1, 2, 3, 4}                K=2, half-transfer
    TGL_perconn  h ∈ {0.25, 0.5, 1, 2, 3, 4}          K=2, half-transfer
    TGL_perweight h ∈ {0.25, 0.5, 1, 2}               K=2, Triton fast path

  Panel (b) — ResNet depth scan, CIFAR-10 (12 cells, 200 epochs)
    ReLU            d ∈ {14, 20, 26, 32}
    TGL_K2_module   d ∈ {14, 20, 26, 32}              from-scratch
    TGL_K2_perconn  d ∈ {14, 20, 26}                  from-scratch
    TGL_K3_module   d ∈ {14, 20, 26, 32}              from-scratch

Per-cell wallclock is measured, reported, and saved. Multi-seed support
via --seeds; aggregated mean/std per cell at the end.

Outputs:
  --results-dir/panel_a/seed_<N>/<cell>.json
  --results-dir/panel_b/seed_<N>/<cell>.json
  --results-dir/panel_a/checkpoints/seed_<N>/...
  --results-dir/panel_b/seed_<N>/checkpoints/...
  --results-dir/summary.json
  --results-dir/table.md     (deltas vs paper)

Usage:
    python scripts/train_fig3ab_grid.py --seeds 42 1337 2024     # the paper's three seeds
    python scripts/train_fig3ab_grid.py --panels a --seeds 42    # panel (a) only
    python scripts/train_fig3ab_grid.py --dry-run                # print the commands
    python scripts/train_fig3ab_grid.py --epochs-a 3 --epochs-b 2  # quick smoke run
    python scripts/aggregate_results.py fig3a fig3b --runs <results-dir>
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

THIS = Path(__file__).resolve().parent
SUBMISSION_ROOT = THIS.parent


# ── Cell tables (exactly what the paper plots) ─────────────────────────────

PANEL_A_RELU      = [0.25, 0.5, 1.0, 2.0, 3.0, 4.0]   # 6 cells
PANEL_A_MODULE    = [0.5, 1.0, 2.0, 3.0, 4.0]         # 5 cells
PANEL_A_PERCONN   = [0.25, 0.5, 1.0, 2.0, 3.0, 4.0]   # 6 cells
PANEL_A_PERWEIGHT = [0.25, 0.5, 1.0, 2.0]             # 4 cells (Triton fast path)
# total panel (a): 21 cells

PANEL_B_DEPTHS_FULL    = [14, 20, 26, 32]
PANEL_B_DEPTHS_PERCONN = [14, 20, 26]                  # paper omits d=32 perconn
# panel (b) cells: ReLU(4) + TGL_K2_mod(4) + TGL_K2_perconn(3) + TGL_K3_mod(4) = 15
# but the paper's resnet_depth_reduction.py only runs ReLU+K2_mod+K3_mod = 12
# (perconn is plotted from a separate run); we follow the paper-plotted JSON: 12.
PANEL_B_K2_PERCONN_PLOTTED = [14, 20, 26]


# ── Cell builders ──────────────────────────────────────────────────────────

def cells_panel_a(seed: int, ckpt_dir: Path, results_dir: Path, epochs: int) -> list[dict]:
    """21 panel-(a) cells. ReLU first (their ckpts are dependencies)."""
    train_py = SUBMISSION_ROOT / "experiments/fig3a_resmlp_width/train.py"
    cells = []
    # Phase 1: ReLU baselines (6)
    for h in PANEL_A_RELU:
        cells.append({
            "name": f"relu_h{h}",
            "method": "ReLU",
            "h": h,
            "cmd": [
                sys.executable, str(train_py),
                "--activation", "relu",
                "--hidden_factor", str(h),
                "--epochs", str(epochs),
                "--seed", str(seed),
                "--results_dir", str(results_dir),
                "--ckpt_dir", str(ckpt_dir),
            ],
        })
    # Phase 2: TGL module-level half-transfer (5)
    for h in PANEL_A_MODULE:
        cells.append({
            "name": f"tgl_module_h{h}",
            "method": "TGL_module",
            "h": h,
            "cmd": [
                sys.executable, str(train_py),
                "--activation", "tgl", "--K", "2",
                "--hidden_factor", str(h),
                "--transfer_from", str(ckpt_dir / f"resmlp_relu_K2_h{h}_best.pt"),
                "--epochs", str(epochs),
                "--seed", str(seed),
                "--results_dir", str(results_dir),
                "--ckpt_dir", str(ckpt_dir),
            ],
        })
    # Phase 3: TGL per-connection half-transfer (6)
    for h in PANEL_A_PERCONN:
        cells.append({
            "name": f"tgl_perconn_h{h}",
            "method": "TGL_perconn",
            "h": h,
            "cmd": [
                sys.executable, str(train_py),
                "--activation", "tgl", "--K", "2",
                "--hidden_factor", str(h),
                "--transfer_from", str(ckpt_dir / f"resmlp_relu_K2_h{h}_best.pt"),
                "--per_connection",
                "--epochs", str(epochs),
                "--seed", str(seed),
                "--results_dir", str(results_dir),
                "--ckpt_dir", str(ckpt_dir),
            ],
        })
    # Phase 4: TGL per-weight half-transfer (4) — Triton fast path
    for h in PANEL_A_PERWEIGHT:
        cells.append({
            "name": f"tgl_perweight_h{h}",
            "method": "TGL_perweight",
            "h": h,
            "cmd": [
                sys.executable, str(train_py),
                "--activation", "tgl", "--K", "2",
                "--hidden_factor", str(h),
                "--transfer_from", str(ckpt_dir / f"resmlp_relu_K2_h{h}_best.pt"),
                "--per_weight",
                "--epochs", str(epochs),
                "--seed", str(seed),
                "--results_dir", str(results_dir),
                "--ckpt_dir", str(ckpt_dir),
            ],
        })
    return cells


def cells_panel_b(seed: int, results_dir: Path, epochs: int,
                  phases: list | None = None) -> list[dict]:
    """12 panel-(b) cells in one process (the runner loops internally over depth × K).

    fig3b_resnet_depth/train.py runs ReLU + TGL K=2 module + TGL K=3 module for d ∈ {14,20,26,32}.
    The TGL_K2_perconn cells the paper plots are run separately via flag.
    """
    train_py = SUBMISSION_ROOT / "experiments/fig3b_resnet_depth/train.py"
    return [{
        "name": "panel_b_full_grid",
        "method": "MULTI",
        "h": None,
        "cmd": [
            sys.executable, str(train_py),
            "--epochs", str(epochs),
            "--seed", str(seed),
            "--results_dir", str(results_dir),
        ] + (["--phases", *phases] if phases else []),
    }]


# ── Cell runner ────────────────────────────────────────────────────────────

def run_cell(cell: dict, log_path: Path, dry_run: bool) -> dict:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"  [{cell['name']:<25s}] $ {shlex.join(cell['cmd'])}")
    print(f"  [{cell['name']:<25s}] log: {log_path}")
    if dry_run:
        return {**cell, "rc": 0, "wallclock_s": 0.0, "log": str(log_path), "dry_run": True}
    t0 = time.time()
    with log_path.open("w") as f:
        rc = subprocess.run(cell["cmd"], stdout=f, stderr=subprocess.STDOUT,
                            cwd=SUBMISSION_ROOT).returncode
    dt = time.time() - t0
    print(f"  [{cell['name']:<25s}] rc={rc} in {dt/60:.1f} min")
    return {**cell, "rc": rc, "wallclock_s": round(dt, 1), "log": str(log_path)}


# ── Aggregation ────────────────────────────────────────────────────────────

def collect_results(panel: str, panel_dir: Path) -> dict:
    """Walk seed_* subfolders, find per-cell JSONs, aggregate."""
    seed_dirs = sorted(panel_dir.glob("seed_*"))
    rows: dict[str, list[float]] = {}
    for sd in seed_dirs:
        for j in sd.glob("*.json"):
            if j.name in ("aggregate.json", "summary.json"):
                continue
            try:
                d = json.loads(j.read_text())
            except Exception:
                continue
            acc = d.get("best_test_acc") or d.get("best_acc") or d.get("test_acc")
            if isinstance(acc, list):
                acc = max(acc)
            if acc is not None:
                rows.setdefault(j.stem, []).append(float(acc))
    out: list[dict] = []
    for cell, accs in sorted(rows.items()):
        if not accs:
            continue
        import statistics
        out.append({
            "cell": cell,
            "n_seeds": len(accs),
            "mean": round(statistics.mean(accs), 3),
            "std": round(statistics.stdev(accs), 3) if len(accs) > 1 else 0.0,
            "min": round(min(accs), 3),
            "max": round(max(accs), 3),
            "values": [round(a, 3) for a in accs],
        })
    return {"panel": panel, "n_seeds": len(seed_dirs), "cells": out}


# ── Driver ─────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", nargs="+", choices=["a", "b"], default=["a", "b"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--epochs-a", type=int, default=300, help="panel (a) epochs (paper: 300)")
    ap.add_argument("--epochs-b", type=int, default=200, help="panel (b) epochs (paper: 200)")
    ap.add_argument("--phases-b", nargs="+", default=None,
                    choices=["relu", "k2", "k3", "perconn"],
                    help="Panel (b) only: which phases to run (default all). Use to "
                         "stage the expensive K=3 arm after the cheap ones.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--continue-on-error", action="store_true")
    args = ap.parse_args()

    if args.results_dir is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.results_dir = SUBMISSION_ROOT / "repro_outputs" / "fig3ab_grid" / ts
    out = args.results_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    print(f"results dir: {out}")
    print(f"panels:      {args.panels}")
    print(f"seeds:       {args.seeds}")
    print(f"epochs (a): {args.epochs_a}   epochs (b): {args.epochs_b}")
    print(f"dry_run:     {args.dry_run}")
    print()

    summary: dict = {"started": datetime.now().isoformat(), "panels": args.panels,
                     "seeds": args.seeds, "epochs_a": args.epochs_a,
                     "epochs_b": args.epochs_b, "dry_run": args.dry_run,
                     "cell_records": []}

    for p in args.panels:
        panel_dir = out / f"panel_{p}"
        panel_dir.mkdir(parents=True, exist_ok=True)
        for seed in args.seeds:
            seed_dir = panel_dir / f"seed_{seed}"
            # Per-seed checkpoint dir. Panel (a)'s checkpoint filenames carry no
            # seed (resmlp_relu_K2_h1.0_best.pt), so a shared dir means a later
            # seed silently overwrites an earlier one's checkpoints. The metrics
            # are unaffected (they live in the per-cell JSONs) but the earlier
            # seed's models become unrecoverable without retraining.
            # Panel (b) is already isolated: it derives its ckpt dir from
            # --results_dir, which is seed_dir.
            ckpt_dir = panel_dir / "checkpoints" / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            ckpt_dir.mkdir(parents=True, exist_ok=True)

            print()
            print("=" * 78)
            print(f"  Panel ({p})  seed={seed}")
            print("=" * 78)
            if p == "a":
                cells = cells_panel_a(seed, ckpt_dir, seed_dir, args.epochs_a)
            else:
                cells = cells_panel_b(seed, seed_dir, args.epochs_b, args.phases_b)
            print(f"  → {len(cells)} cells")

            for cell in cells:
                log = seed_dir / f"{cell['name']}.log"
                rec = run_cell(cell, log, args.dry_run)
                rec["panel"] = p
                rec["seed"] = seed
                summary["cell_records"].append(rec)
                # Persist incrementally
                (out / "summary.json").write_text(json.dumps(summary, indent=2))
                if rec["rc"] != 0 and not args.continue_on_error and not args.dry_run:
                    print(f"\nABORTED at panel={p} seed={seed} cell={cell['name']}; rc={rec['rc']}")
                    return rec["rc"]

        if not args.dry_run:
            agg = collect_results(p, panel_dir)
            (panel_dir / "aggregate.json").write_text(json.dumps(agg, indent=2))
            summary[f"panel_{p}_aggregate"] = agg

    summary["finished"] = datetime.now().isoformat()
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # Markdown table per panel
    md = ["# Paper Fig. 3 reproduction\n",
          f"- Started: {summary['started']}",
          f"- Finished: {summary['finished']}",
          f"- Seeds:   {args.seeds}",
          f"- Epochs (a): {args.epochs_a}, epochs (b): {args.epochs_b}\n"]
    for p in args.panels:
        agg = summary.get(f"panel_{p}_aggregate", {})
        md.append(f"## Panel ({p})")
        md.append(f"- {agg.get('n_seeds', 0)} seeds, {len(agg.get('cells', []))} cells\n")
        md.append("| cell | mean | std | values |")
        md.append("|---|---|---|---|")
        for c in agg.get("cells", []):
            md.append(f"| {c['cell']} | {c['mean']:.2f} | {c['std']:.2f} | {c['values']} |")
        md.append("")
    (out / "table.md").write_text("\n".join(md) + "\n")

    print()
    print("=" * 78)
    print(f"  DONE — results: {out}")
    print(f"  summary: {out/'summary.json'}")
    print(f"  table:   {out/'table.md'}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
