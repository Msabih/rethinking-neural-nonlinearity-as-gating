#!/usr/bin/env python
"""Table 5 (left): run the VGG-BN depth grid, 3 seeds, a few runs in parallel on one GPU.

Grid (width 32): ReLU at depths 6-16 and TG_W K=2 at depths 6-12. ReLU runs deeper
because every depth-reduction comparison needs a deeper baseline.
Each run writes its own JSON to experiments/table5_vgg_svhn/results/; completed runs
are skipped, so the driver can be restarted.

    python experiments/table5_vgg_svhn/train_grid.py --dry-run
    python experiments/table5_vgg_svhn/train_grid.py                     # seeds 42 1337 2024
    python scripts/aggregate_results.py table5 --runs experiments/table5_vgg_svhn/results
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

THIS = Path(__file__).resolve().parent
SUB = THIS.parent
TRAIN = THIS / "train_vgg.py"
OUT = THIS / "results"
LOGS = OUT / "logs"

DEPTHS_BY_ARM = {"relu": [6, 8, 10, 12, 14, 16], "tgw": [6, 8, 10, 12]}
MAX_CONCURRENT = 4


WIDTH = 32


def name_of(depth, arm, seed, K=2):
    return f"vgg{depth}_w{WIDTH}_{arm}" + (f"_K{K}" if arm == "tgw" else "") + \
           (f"_s{seed}" if seed != 42 else "")


def running_now() -> set[tuple[int, str]]:
    """(depth, arm) pairs already training, so a relaunch cannot duplicate them.

    Needed because the driver can be restarted (e.g. to retrim the grid) while
    its previous children are still alive -- they survive as orphans and finish
    normally, but have written no JSON yet, so `done()` cannot see them.
    """
    try:
        out = subprocess.run(["pgrep", "-af", "train_vgg.py"],
                             capture_output=True, text=True).stdout
    except Exception:
        return set()
    live = set()
    for line in out.splitlines():
        toks = line.split()
        if "--depth" in toks and "--arm" in toks:
            try:
                live.add((int(toks[toks.index("--depth") + 1]),
                          toks[toks.index("--arm") + 1]))
            except (ValueError, IndexError):
                pass
    return live


def done(depth, arm, seed, epochs):
    f = OUT / f"{name_of(depth, arm, seed)}.json"
    if not f.exists():
        return False
    try:
        return len(json.loads(f.read_text()).get("history", [])) >= epochs
    except json.JSONDecodeError:
        return False


def one(job):
    depth, arm, seed, epochs = job
    nm = name_of(depth, arm, seed)
    cmd = [sys.executable, str(TRAIN), "--arm", arm, "--depth", str(depth),
           "--seed", str(seed), "--epochs", str(epochs),
           "--width", str(WIDTH), "--no-compile"]
    t0 = time.time()
    with (LOGS / f"{nm}.log").open("w") as fh:
        fh.write("# " + " ".join(cmd) + "\n")
        fh.flush()
        rc = subprocess.call(cmd, cwd=str(SUB), stdout=fh, stderr=subprocess.STDOUT)
    print(f"  {'ok  ' if rc == 0 else f'FAIL({rc})'} {nm:22s} {(time.time()-t0)/60:6.1f} min",
          flush=True)
    return nm, rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 1337, 2024])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-concurrent", type=int, default=MAX_CONCURRENT)
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    live = running_now()
    if live:
        print(f"already training (left alone): "
              f"{', '.join(f'd{d}-{arm}' for d, arm in sorted(live))}")
    jobs = [(d, arm, seed, a.epochs)
            for seed in a.seeds
            for arm, depths in DEPTHS_BY_ARM.items() for d in depths
            if not done(d, arm, seed, a.epochs) and (d, arm) not in live]
    # Seed 42 first, then TG_W before ReLU (slower runs first), deepest first.
    jobs.sort(key=lambda j: (j[2] != 42, j[1] != "tgw", -j[0]))

    print(f"{len(jobs)} runs pending (seeds {a.seeds}, {a.epochs} epochs), "
          f"{a.max_concurrent}-way concurrent")
    for d, arm, s, e in jobs:
        print(f"  {name_of(d, arm, s)}")
    if a.dry_run:
        return

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.max_concurrent) as ex:
        list(ex.map(one, jobs))
    print(f"\nall {len(jobs)} runs done in {(time.time()-t0)/3600:.2f} h", flush=True)
    print("aggregate with: python scripts/aggregate_results.py table5 --runs "
          "experiments/table5_vgg_svhn/results")


if __name__ == "__main__":
    main()
