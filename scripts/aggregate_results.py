#!/usr/bin/env python3
"""Recompute every multi-seed number in the paper from the per-run results.

    python scripts/aggregate_results.py              # all artifacts, paper-style tables
    python scripts/aggregate_results.py fig3a fig3d  # selected artifacts
    python scripts/aggregate_results.py --check      # also diff against the shipped JSONs
    python scripts/aggregate_results.py fig3a --runs repro_outputs/fig3ab   # from fresh runs
    python scripts/aggregate_results.py table5 --runs experiments/table5_vgg_svhn/results

Inputs are the per-run files in data/results/ (or, with --runs, the per-cell JSONs
written by scripts/train_fig3ab_grid.py). Statistics follow the paper:
mean ± sample standard deviation (ddof = 1) over seeds.

Artifacts
  fig3a   ResMLP width scan, CIFAR-10                -> data/results/fig3a_resmlp_summary.json
  fig3b   ResNet depth scan, CIFAR-10                -> data/results/fig3b_resnet_summary.json
  fig3c   DeepSpeech2 on AN4, test WER               (from data/results/fig3c_ds2_an4.json)
  fig3d   training-step speedup + App. D sensitivity -> data/results/fig3d_speedup_sensitivity.json
  table5  VGG-BN depth and ResMLP-on-SVHN width
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import statistics as st
import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "data" / "results"


def load(name: str):
    return json.loads((RES / name).read_text())


def ms(vals) -> str:
    return f"{st.mean(vals):.2f}±{st.stdev(vals):.2f}" if len(vals) > 1 else f"{vals[0]:.2f}"


# ── Fig. 3(a)/(b): plot-ready summaries ─────────────────────────────────────
# Each series lists the x-values the paper draws.
SPEC = {
    "fig3a": {
        "runs": "fig3a_resmlp_runs.json", "summary": "fig3a_resmlp_summary.json",
        "x_key": "h", "x_name": "hidden_factor", "x_label": "width multiplier h (hidden_factor)",
        "title": "ResMLP width scan (Fig. 3a)", "epochs": 300,
        "series": [
            ("ReLU", "ReLU baseline", [0.25, 0.5, 1.0, 2.0, 3.0, 4.0]),
            ("TGL_module", "TGW (module gating)", [0.5, 1.0, 2.0, 3.0, 4.0]),
            ("TGL_perconn", "TGW (per-connection)", [0.25, 0.5, 1.0, 2.0, 3.0, 4.0]),
            ("TGL_perweight", "TGW (per-weight)", [0.25, 0.5, 1.0, 2.0]),
        ],
    },
    "fig3b": {
        "runs": "fig3b_resnet_runs.json", "summary": "fig3b_resnet_summary.json",
        "x_key": "depth", "x_name": "depth", "x_label": "ResNet depth",
        "title": "ResNet depth scan (Fig. 3b)", "epochs": 200,
        "series": [
            ("ReLU", "ReLU baseline", [14, 20, 26, 32]),
            ("TGL_K2", "TGW K=2 (module gating)", [14, 20, 26, 32]),
            ("TGL_K3", "TGW K=3 (module gating)", [14, 20, 26, 32]),
            ("TGL_K2_perconn", "TGW K=2 (per-connection)", [14, 20, 26]),
        ],
    },
}
T95 = {2: 12.706, 3: 4.303}  # Student t, two-sided 95%, df = n - 1


def cells_from_runner(panel: str, run_dir: Path) -> dict:
    """Per-cell JSONs written by scripts/train_fig3ab_grid.py -> {(method, x): {seed: acc}}."""
    cells: dict = {}
    sub = "panel_a" if panel == "fig3a" else "panel_b"
    for f in sorted(glob.glob(str(run_dir / sub / "seed_*" / "*.json"))):
        d = json.loads(Path(f).read_text())
        name = Path(f).name
        seed = name.split("seed")[-1].split(".")[0]
        if panel == "fig3a":
            meth = ("ReLU" if d["activation"] == "relu" else "TGL_perweight" if "perweight" in name
                    else "TGL_perconn" if "perconn" in name else "TGL_module")
            x = d["hidden_factor"]
        else:
            meth, x = d["approach"], d["depth"]
        c = cells.setdefault((meth, x), {"total_params": d.get("total_params"), "seeds": {}})
        c["seeds"][seed] = d["best_acc"]
    return cells


def cells_from_shipped(panel: str) -> dict:
    runs = load(SPEC[panel]["runs"])["cells"]
    key = SPEC[panel]["x_key"]
    return {(c["method"], c[key]): {"total_params": c.get("total_params"),
                                    "seeds": {s: v["best_acc"] for s, v in c["seeds"].items()}}
            for c in runs.values()}


def summarize_panel(panel: str, cells: dict) -> dict:
    spec = SPEC[panel]
    series = []
    for meth, label, xs in spec["series"]:
        pts = []
        for x in xs:
            c = cells.get((meth, x))
            if c is None:
                continue
            vals = list(c["seeds"].values())
            n, mean = len(vals), st.mean(vals)
            sd = st.stdev(vals) if n > 1 else 0.0
            sem = sd / math.sqrt(n) if n > 1 else 0.0
            t = T95.get(n, 1.96)
            pts.append({spec["x_key"]: x, "x": x, "mean": round(mean, 4), "std": round(sd, 4),
                        "n_seeds": n, "band_lo": round(mean - sd, 4), "band_hi": round(mean + sd, 4),
                        "sem": round(sem, 4), "ci95_lo": round(mean - t * sem, 4),
                        "ci95_hi": round(mean + t * sem, 4),
                        "per_seed": dict(sorted(c["seeds"].items())), "total_params": c["total_params"]})
        series.append({"method": meth, "label": label,
                       "n_seeds": sorted({p["n_seeds"] for p in pts}), "points": pts})
    return {"panel": panel[-1], "title": spec["title"], "dataset": "CIFAR-10",
            "x_axis": {"key": spec["x_key"], "name": spec["x_name"], "label": spec["x_label"]},
            "y_axis": {"key": "mean", "label": "best test accuracy (%)"},
            "band": "band_lo / band_hi = mean ± 1 sample std over seeds; sem and ci95 (Student t) also given",
            "epochs": spec["epochs"], "series": series}


def report_panel(panel: str, summary: dict) -> None:
    print(f"\n{summary['title']}: mean ± std over seeds, test accuracy (%)")
    for s in summary["series"]:
        row = "  ".join(f"{p['x']:g}: {p['mean']:.2f}±{p['std']:.2f}" for p in s["points"])
        print(f"  {s['label']:28s} {row}")


# ── Fig. 3(c): DeepSpeech2 on AN4 ───────────────────────────────────────────
def fig3c() -> dict:
    runs = load("fig3c_ds2_an4.json")["runs"]
    out = {}
    print("\nFig. 3(c): DeepSpeech2 on AN4, test WER (%), mean ± std")
    print("  H=192 uses the four budget-matched seeds s0-s3; runs flagged as a "
          "generalisation failure (best val WER > 35) are excluded")
    for H, v in runs.items():
        row = {}
        for arm in ("std", "tgl"):
            r = v[arm]
            keys = [k for k in r if (k.startswith("s") if H == "192" else not k.startswith("s"))]
            wer = [r[k]["test_wer"] for k in keys if not r[k].get("excluded_generalisation_failure")]
            row[arm] = (st.mean(wer), st.stdev(wer), len(wer))
        out[int(H)] = row
        print(f"  H={H:>4s}  std LSTM {row['std'][0]:5.2f}±{row['std'][1]:.2f}   "
              f"TG_A {row['tgl'][0]:5.2f}±{row['tgl'][1]:.2f}   (n={row['tgl'][2]})")
    return out


# ── Fig. 3(d): training-step speedup ────────────────────────────────────────
CURVES = {  # (baseline curve, recipe curve, lower is better)
    "cifar10_tgk2_c2neg_vs_silu": ("baseline_curve_per_epoch", "recipe_curve_per_epoch", False),
    "cifar100_tgk2_c2neg_vs_gelu": ("baseline_curve_per_epoch", "recipe_curve_per_epoch", False),
    "ds2_an4_l4_vs_std": ("baseline_curve_per_epoch_val_wer", "recipe_curve_per_epoch_val_wer", True),
    "mamba_hippocampus_tgk2_vs_silu": ("baseline_mc_dice", "recipe_mc_dice", False),
}
LABEL = {"cifar10_tgk2_c2neg_vs_silu": "C10", "cifar100_tgk2_c2neg_vs_gelu": "C100",
         "ds2_an4_l4_vs_std": "DS2", "mamba_hippocampus_tgk2_vs_silu": "Mamba"}


def smooth_centred(x, w):
    h = w // 2
    return [sum(x[max(0, i - h):i + h + 1]) / len(x[max(0, i - h):i + h + 1]) for i in range(len(x))]


def smooth_trailing(x, w):
    if w <= 1:
        return list(x)
    return [sum(x[max(0, i - w + 1):i + 1]) / (i + 1 - max(0, i - w + 1)) for i in range(len(x))]


def first_cross(curve, level, lower):
    return next((i + 1 for i, v in enumerate(curve) if (v <= level if lower else v >= level)), None)


def headline_speedup(b, r, lower):
    """Paper definition: centred rolling-3 smoothing; level = mean of the raw baseline's last 6 evals."""
    level = sum(b[-6:]) / 6
    return first_cross(smooth_centred(b, 3), level, lower) / first_cross(smooth_centred(r, 3), level, lower)


def grid_speedup(b, r, w, n, lower):
    """App. D sensitivity grid: trailing window w; level = mean of the smoothed baseline's last n evals."""
    bs, rs = smooth_trailing(b, w), smooth_trailing(r, w)
    level = sum(bs[-n:]) / n
    tb, tr = first_cross(bs, level, lower), first_cross(rs, level, lower)
    return (tb / tr if tb and tr else None), tb, tr, level


def fig3d() -> dict:
    exps = load("fig3d_speedup.json")["experiments"]
    grid = {}
    print("\nFig. 3(d): training-step speedup, mean ± std over 3 seeds")
    for k, (bk, rk, lower) in CURVES.items():
        sp = [headline_speedup(s[bk], s[rk], lower) for s in exps[k]["seeds"]]
        cells = {}
        for w, n in product((1, 3, 5), (4, 6, 8)):
            per = {}
            for s in exps[k]["seeds"]:
                v, tb, tr, lvl = grid_speedup(s[bk], s[rk], w, n, lower)
                per[str(s["seed"])] = {"speedup": v, "t_baseline": tb, "t_recipe": tr, "level": lvl}
            vals = [p["speedup"] for p in per.values() if p["speedup"] is not None]
            cells[f"window{w}_last{n}"] = {"is_paper_default": (w, n) == (3, 6), "per_seed": per,
                                           "mean": st.mean(vals)}
        grid[k] = {"cells": cells}
        means = [c["mean"] for c in cells.values()]
        print(f"  {LABEL[k]:6s} {ms(sp)}×   sensitivity over 9 settings: {min(means):.2f}–{max(means):.2f}×")
    return grid


# ── Table 5 ─────────────────────────────────────────────────────────────────
def table5(run_dir: Path | None = None) -> None:
    if run_dir:  # per-run JSONs written by experiments/table5_vgg_svhn/train_vgg.py
        runs = {f.stem: json.loads(f.read_text()) for f in sorted(run_dir.glob("vgg*_w*.json"))}
    else:
        runs = load("table5_vgg_depth.json")["runs"]
    print("\nTable 5 (left): VGG-BN depth scan, CIFAR-10, width 32, accuracy (%)")
    for d in (6, 8, 10, 12, 14, 16):
        row = []
        for arm in ("relu", "tgw"):
            v = [r for r in runs.values() if r["depth"] == d and r["arm"] == arm and r["width"] == 32]
            row.append(f"{ms([r['best_test_acc'] for r in v])} ({v[0]['params'] / 1e3:.0f}K)" if v else "—")
        print(f"  depth {d:2d}   ReLU {row[0]:22s} TG_W K=2 {row[1]}")
    if run_dir:
        return
    svhn = load("table5_svhn_width.json")["per_seed_best_acc"]
    print("Table 5 (right): ResMLP width scan, SVHN, accuracy (%)")
    for h in (0.5, 1.0, 2.0, 3.0):
        print(f"  h={h:<4g} ReLU {ms(list(svhn[f'ReLU_h{h}'].values()))}   "
              f"TG_W K=2 {ms(list(svhn[f'TGW_h{h}'].values()))}")


# ── checking ────────────────────────────────────────────────────────────────
def numeric_leaves(o, p=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from numeric_leaves(v, f"{p}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from numeric_leaves(v, f"{p}[{i}]")
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield p, o


def compare(name: str, new, old, tol=1e-9) -> bool:
    a, b = dict(numeric_leaves(new)), dict(numeric_leaves(old))
    common = a.keys() & b.keys()
    bad = [k for k in common if abs(a[k] - b[k]) > tol]
    ok = not bad and len(common) == len(b)
    print(f"  check {name}: {len(common)}/{len(b)} numbers compared, {len(bad)} differ -> {'OK' if ok else 'MISMATCH'}")
    for k in bad[:5]:
        print(f"    {k}: {a[k]} vs shipped {b[k]}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("artifacts", nargs="*", choices=["fig3a", "fig3b", "fig3c", "fig3d", "table5"])
    ap.add_argument("--check", action="store_true", help="diff regenerated summaries against the shipped JSONs")
    ap.add_argument("--runs", type=Path, help="directory with fresh per-run JSONs (fig3a/fig3b/table5)")
    ap.add_argument("--out", type=Path, help="write regenerated summaries to this directory")
    args = ap.parse_args()
    todo = args.artifacts or ["fig3a", "fig3b", "fig3c", "fig3d", "table5"]
    ok = True
    for a in todo:
        if a in SPEC:
            cells = cells_from_runner(a, args.runs) if args.runs else cells_from_shipped(a)
            summary = summarize_panel(a, cells)
            report_panel(a, summary)
            if args.check and not args.runs:
                ok &= compare(SPEC[a]["summary"], summary["series"], load(SPEC[a]["summary"])["series"])
            if args.out:
                args.out.mkdir(parents=True, exist_ok=True)
                (args.out / SPEC[a]["summary"]).write_text(json.dumps(summary, indent=2))
        elif a == "fig3c":
            fig3c()
        elif a == "fig3d":
            grid = fig3d()
            if args.check:
                shipped = {k: {"cells": {c: {"per_seed": v["per_seed"], "mean": v["mean"]}
                                         for c, v in g["cells"].items()}}
                           for k, g in load("fig3d_speedup_sensitivity.json")["robustness_grid"].items()}
                mine = {k: {"cells": {c: {"per_seed": v["per_seed"], "mean": v["mean"]}
                                      for c, v in g["cells"].items()}} for k, g in grid.items()}
                ok &= compare("fig3d_speedup_sensitivity.json", mine, shipped, tol=1e-12)
        elif a == "table5":
            table5(args.runs)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
