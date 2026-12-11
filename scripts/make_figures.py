#!/usr/bin/env python3
"""Render Fig. 3 (complexity-expressiveness tradeoff, 2x2) from the shipped results.

    python scripts/make_figures.py                 # -> assets/fig3.png and assets/fig3.pdf
    python scripts/make_figures.py --out my_dir

The paper's TikZ version is figures/fig3_complexity_expressiveness.tex; both are
drawn from the numbers recomputed by scripts/aggregate_results.py.
"""
from __future__ import annotations

import argparse
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import aggregate_results as agg  # noqa: E402

# Wong (2011) colour-blind-safe palette, as in the paper; markers add a second cue.
STYLE = {
    "ReLU": ("#0072B2", "o", "ReLU"),
    "TGL_module": ("#E69F00", "s", "TG$_W$, K=2"),
    "TGL_perconn": ("#009E73", "^", "TG$_S$, K=2"),
    "TGL_K2": ("#E69F00", "s", "TG$_W$, K=2"),
    "TGL_K3": ("#CC79A7", "D", "TG$_W$, K=3"),
    "std": ("#0072B2", "o", "LSTM (tanh)"),
    "tgl": ("#D55E00", "v", "TG$_A$ (const), K=2"),
}
INK, MUTED, GRID = "#1f1f1f", "#5f5f5f", "#e6e6e6"


def style_axes(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=8)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=MUTED, labelsize=8.5)


def line(ax, xs, mean, sd, key):
    color, marker, label = STYLE[key]
    lo = [m - s for m, s in zip(mean, sd)]
    hi = [m + s for m, s in zip(mean, sd)]
    ax.fill_between(xs, lo, hi, color=color, alpha=0.15, linewidth=0)
    ax.plot(xs, mean, color=color, linewidth=2, marker=marker, markersize=6,
            markeredgecolor="white", markeredgewidth=1.2, label=label, zorder=3)


def panel_ab(ax, fig, methods, title, xlabel, xticks=None):
    s = agg.summarize_panel(fig, agg.cells_from_shipped(fig))
    for series in s["series"]:
        if series["method"] not in methods:
            continue
        pts = [p for p in series["points"] if fig != "fig3a" or p["x"] >= 0.5]
        xs = [p["x"] for p in pts]
        line(ax, xs, [p["mean"] for p in pts], [p["std"] for p in pts], series["method"])
    style_axes(ax, title, xlabel, "test accuracy (%)")
    if xticks:
        ax.set_xticks(xticks, [f"{t:g}" for t in xticks])
    ax.margins(x=0.08)


def panel_c(ax):
    runs = agg.load("fig3c_ds2_an4.json")["runs"]
    Hs = sorted(int(h) for h in runs)
    for arm in ("std", "tgl"):
        m, s = [], []
        for H in Hs:
            r = runs[str(H)][arm]
            keys = [k for k in r if (k.startswith("s") if H == 192 else not k.startswith("s"))]
            w = [r[k]["test_wer"] for k in keys if not r[k].get("excluded_generalisation_failure")]
            m.append(st.mean(w)), s.append(st.stdev(w))
        line(ax, Hs, m, s, arm)
    ax.set_xscale("log", base=2)
    ax.set_xticks(Hs, [str(h) for h in Hs])
    ax.minorticks_off()
    style_axes(ax, "(c) DeepSpeech2 on AN4", "hidden size H", "test WER (%, lower is better)")
    ax.margins(x=0.1)


def panel_d(ax):
    exps = agg.load("fig3d_speedup.json")["experiments"]
    names = ["CNN\nCIFAR-10", "CNN\nCIFAR-100", "DS2\nAN4", "MambaMIM\nMSD"]
    means, sds = [], []
    for k, (bk, rk, lower) in agg.CURVES.items():
        sp = [agg.headline_speedup(s[bk], s[rk], lower) for s in exps[k]["seeds"]]
        means.append(st.mean(sp)), sds.append(st.stdev(sp))
    xs = range(len(names))
    ax.bar(xs, means, width=0.55, color="#0072B2", edgecolor="white", linewidth=2, zorder=3)
    ax.errorbar(xs, means, yerr=sds, fmt="none", ecolor=INK, elinewidth=1.2, capsize=4, zorder=4)
    for x, m, s in zip(xs, means, sds):
        ax.annotate(f"{m:.2f}×", (x, m + s), xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=8.5, color=INK)
    ax.axhline(1.0, color=MUTED, linestyle="--", linewidth=1, zorder=2)
    ax.set_xticks(list(xs), names)
    ax.set_ylim(0, max(m + s for m, s in zip(means, sds)) * 1.2)
    style_axes(ax, "(d) Training-step speedup of TG$_A$", "", "speedup over baseline (×), 3 seeds")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "assets")
    args = ap.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "white"})
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 7.6))
    panel_ab(axs[0, 0], "fig3a", {"ReLU", "TGL_module", "TGL_perconn"},
             "(a) ResMLP width scan, CIFAR-10", "width multiplier h", [0.5, 1, 2, 3, 4])
    panel_ab(axs[0, 1], "fig3b", {"ReLU", "TGL_K2", "TGL_K3"},
             "(b) ResNet depth scan, CIFAR-10", "depth", [14, 20, 26, 32])
    panel_c(axs[1, 0])
    panel_d(axs[1, 1])
    for ax in (axs[0, 0], axs[0, 1], axs[1, 0]):
        ax.legend(frameon=False, fontsize=8, loc="lower right" if ax is not axs[1, 0] else "upper right")
    fig.tight_layout(h_pad=2.2, w_pad=2.5)
    args.out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(args.out / f"fig3.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {args.out / 'fig3.png'} and {args.out / 'fig3.pdf'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
