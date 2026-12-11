#!/usr/bin/env python3
"""Check every coordinate of the paper's Fig. 3 against the shipped results.

    python scripts/verify_reproduction.py

Parses all `\\addplot ... coordinates {...}` blocks in
figures/fig3_complexity_expressiveness.tex and checks each (x, y) against the values
recomputed from data/results/ by scripts/aggregate_results.py: series means and
±1-std band edges for panels (a)-(c), bar heights and error bars for panel (d).
Exits non-zero if any plotted value is not backed by the data.
"""
from __future__ import annotations

import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import aggregate_results as agg  # noqa: E402

TEX = ROOT / "figures" / "fig3_complexity_expressiveness.tex"
TOL = 0.006  # the figure rounds to two decimals


def expected_points() -> dict[str, set]:
    exp = {"a": set(), "b": set(), "c": set(), "d": set()}
    xb = {14: 1, 20: 2, 26: 3, 32: 4}  # panel (b) uses categorical x positions
    for fig, panel in (("fig3a", "a"), ("fig3b", "b")):
        s = agg.summarize_panel(fig, agg.cells_from_shipped(fig))
        for series in s["series"]:
            for p in series["points"]:
                x = p["x"] if panel == "a" else xb[p["x"]]
                exp[panel] |= {(x, p["mean"]), (x, p["band_lo"]), (x, p["band_hi"])}
    runs = agg.load("fig3c_ds2_an4.json")["runs"]
    for H, v in runs.items():
        for arm in ("std", "tgl"):
            r = v[arm]
            keys = [k for k in r if (k.startswith("s") if H == "192" else not k.startswith("s"))]
            w = [r[k]["test_wer"] for k in keys if not r[k].get("excluded_generalisation_failure")]
            m, sd = st.mean(w), st.stdev(w)
            exp["c"] |= {(int(H), m), (int(H), m - sd), (int(H), m + sd)}
    exps = agg.load("fig3d_speedup.json")["experiments"]
    for i, (k, (bk, rk, lower)) in enumerate(agg.CURVES.items(), 1):
        sp = [agg.headline_speedup(s[bk], s[rk], lower) for s in exps[k]["seeds"]]
        exp["d"] |= {(i, st.mean(sp)), (i, st.stdev(sp))}
    return exp


def plotted_points() -> list[tuple[str, float, float]]:
    tex = TEX.read_text()
    starts = [(m.start(), m.group(1)) for m in re.finditer(r"% Panel \(([abcd])\)", tex)]
    pts = []
    for block in re.finditer(r"\\addplot\[[^\]]*\]\s*coordinates\s*\{([^}]*)\}", tex):
        panel = [p for pos, p in starts if pos < block.start()][-1]
        body = re.sub(r"\+-\s*\([^)]*\)", "", block.group(1))  # drop error-bar offsets
        for x, y in re.findall(r"\(\s*([\d.]+)\s*,\s*([\d.]+)\s*\)", body):
            pts.append((panel, float(x), float(y)))
    # error bars written inside the coordinate block, e.g. {(1, 2.04) +- (0, 0.23)}
    for m in re.finditer(r"\((\d)\s*,\s*([\d.]+)\)\s*\+-\s*\(0\s*,\s*([\d.]+)\)", tex):
        pts.append(("d", float(m.group(1)), float(m.group(3))))
    return pts


def main() -> int:
    exp = expected_points()
    missing = []
    pts = plotted_points()
    for panel, x, y in pts:
        if not any(abs(x - ex) < 1e-6 and abs(y - ey) < TOL for ex, ey in exp[panel]):
            missing.append((panel, x, y))
    n = len(pts)
    print(f"{TEX.relative_to(ROOT)}: {n} plotted values, {n - len(missing)} backed by data/results/")
    for panel, x, y in missing:
        print(f"  panel ({panel}): ({x:g}, {y:g}) has no matching value in the results")
    print("PASS" if not missing else "FAIL")
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())
