#!/usr/bin/env python
"""Fig. 3(c): train the DeepSpeech2 / AN4 grid (standard LSTM vs TG_A) over several seeds.

Recipe (Appendix D): AdamW, main lr 3e-4, main weight decay 1e-5, TG weight decay 0,
ExponentialLR(gamma = 0.99), batch 8, gradient clip 400, AN4 splits 853 / 95 / 130.
Per hidden size H, the TG learning-rate scale and epoch budget follow the paper:

    H     TG lr scale   epochs   seeds
    128   1.0           50       42, 1337, 2024
    192   0.25          50       0, 1, 2, 3  (budget-matched seeds)
    256   1.0           50       42, 1337, 2024
    512   0.25          50       42, 1337, 2024

Runs are serial (train.py updates one shared results JSON) and resumable: a run whose
full history is already recorded is skipped.

    python experiments/fig3c_ds2_an4/train_seeds.py --dry-run
    python experiments/fig3c_ds2_an4/train_seeds.py --H 128 256
    python experiments/fig3c_ds2_an4/eval_checkpoints.py --ckpt-dirs experiments/fig3c_ds2_an4/checkpoints_scratch
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

THIS = Path(__file__).resolve().parent
TRAIN = THIS / "train.py"
RESULTS = THIS / "results" / "results_scratch.json"
LOGS = THIS / "results" / "logs"

CONFIG = {  # H: (TG lr scale, epochs, seeds)
    128: (1.0, 50, [42, 1337, 2024]),
    192: (0.25, 50, [0, 1, 2, 3]),
    256: (1.0, 50, [42, 1337, 2024]),
    512: (0.25, 50, [42, 1337, 2024]),
}


def run_name(kind: str, H: int, seed: int, scale: float) -> str:
    """Same name train.py derives from its arguments."""
    suffix = f"_tglscale{scale}" if kind == "tgl" and scale != 1.0 else ""
    suffix += f"_s{seed}" if seed != 42 else ""
    return f"scratch_{kind}_h{H}_L5{suffix}"


def command(kind: str, H: int, seed: int, scale: float, epochs: int) -> list[str]:
    cmd = [sys.executable, str(TRAIN), "--kind", kind, "--H", str(H), "--L", "5",
           "--epochs", str(epochs), "--seed", str(seed)]
    if kind == "tgl" and scale != 1.0:
        cmd += ["--tgl_lr_scale", str(scale)]
    return cmd


def finished(name: str, epochs: int) -> bool:
    if not RESULTS.exists():
        return False
    rec = json.loads(RESULTS.read_text()).get(name)
    return bool(rec and len(rec.get("history", [])) >= epochs)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--H", nargs="+", type=int, choices=sorted(CONFIG), default=sorted(CONFIG))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    jobs = []
    for H in args.H:
        scale, epochs, seeds = CONFIG[H]
        for seed in seeds:
            for kind in ("std", "tgl"):
                name = run_name(kind, H, seed, scale)
                if not finished(name, epochs):
                    jobs.append((name, command(kind, H, seed, scale, epochs)))
    print(f"{len(jobs)} runs pending")
    for name, cmd in jobs:
        print(f"  {name}: {' '.join(cmd[1:])}")
    if args.dry_run or not jobs:
        return 0

    LOGS.mkdir(parents=True, exist_ok=True)
    for i, (name, cmd) in enumerate(jobs, 1):
        t0 = time.time()
        with (LOGS / f"{name}.log").open("w") as log:
            rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(THIS))
        print(f"[{i}/{len(jobs)}] {name}: {'ok' if rc == 0 else f'FAILED ({rc})'} "
              f"in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
