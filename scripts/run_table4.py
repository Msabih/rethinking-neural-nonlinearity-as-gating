#!/usr/bin/env python3
"""Table 4: TG conversion without fine-tuning, all rows.

    IMAGENET_DIR=/path/to/imagenet python scripts/run_table4.py
    python scripts/run_table4.py --rows rnn                 # no dataset needed
    python scripts/run_table4.py --rows resnet50 vit_k2     # a subset

Vision rows need the ImageNet validation set ($IMAGENET_DIR with a val/ folder).
Results are written to repro_outputs/table4/ and summarised against the paper.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VISION = ROOT / "experiments" / "table4_vision_conversion"
OUT = ROOT / "repro_outputs" / "table4"

# row: (command, result file, paper baseline, paper TG)
ROWS = {
    "resnet50": (["convert_and_eval.py", "--model", "resnet50", "--num-samples", "50000", "--batch-size", "256"],
                 "conversion/resnet50_imagenet_conversion.json", 80.35, 80.35),
    "efficientnet_b0": (["convert_and_eval.py", "--model", "efficientnet_b0", "--num-samples", "50000", "--batch-size", "64"],
                        "conversion/efficientnet_b0_imagenet_conversion.json", 77.67, 77.67),
    "vit_k2": (["convert_and_eval.py", "--model", "vit_base_patch16_224", "--num-samples", "50000", "--batch-size", "64"],
               "conversion/vit_base_patch16_224_imagenet_conversion.json", 81.10, 80.01),
    "vit_k2_calibrated": (["calibrate_and_eval.py", "--K", "2", "--test-samples", "49000"],
                          "calibration/vit_base_patch16_224_imagenet_K2_calibration.json", 80.86, 80.46),
    "vit_k3_calibrated": (["calibrate_and_eval.py", "--K", "3", "--test-samples", "5000"],
                          "calibration/vit_base_patch16_224_imagenet_K3_calibration.json", 85.14, 85.14),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", nargs="+", choices=[*ROWS, "rnn"], default=[*ROWS, "rnn"])
    ap.add_argument("--device", default=None, help="cuda or cpu (default: auto)")
    args = ap.parse_args()

    vision = [r for r in args.rows if r in ROWS]
    if vision and not os.path.isdir(os.path.join(os.environ.get("IMAGENET_DIR", ""), "val")):
        print("IMAGENET_DIR is not set or has no val/ folder; skipping the vision rows.")
        vision = []
    summary = []
    for row in vision:
        cmd, result, base, tg = ROWS[row]
        full = [sys.executable, str(VISION / cmd[0]), *cmd[1:], "--dataset", "imagenet"]
        env = dict(os.environ)
        if args.device:
            env["TGL_DEVICE"] = args.device  # read by calibrate_and_eval.py
            if cmd[0] == "convert_and_eval.py":
                full += ["--device", args.device]
        print("$", " ".join(full[1:]), flush=True)
        subprocess.call(full, cwd=str(ROOT), env=env)
        f = OUT / result
        if f.exists():
            r = json.loads(f.read_text())
            summary.append((row, 100 * r["baseline_accuracy"], 100 * r["tgl_accuracy"], base, tg))
    if "rnn" in args.rows:
        rc = subprocess.call([sys.executable, str(ROOT / "experiments/table4_rnn_conversion/rnn_conversion.py")])
        print(f"RNN rows: conversion {'exact' if rc == 0 else 'NOT exact'}")
    if summary:
        print(f"\n{'row':20s} {'baseline':>9s} {'TG':>7s} {'Δ':>6s}   paper: baseline / TG")
        for row, b, t, pb, pt in summary:
            print(f"{row:20s} {b:9.2f} {t:7.2f} {t - b:+6.2f}   {pb:.2f} / {pt:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
