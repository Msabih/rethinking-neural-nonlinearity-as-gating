#!/usr/bin/env python3
"""One entry point for every result in "Rethinking Neural Nonlinearity as Gating".

    python reproduce.py                    # list the paper items and how each is reproduced
    python reproduce.py fig3               # regenerate Fig. 3 from the released results (seconds, CPU)
    python reproduce.py fig3a --eval       # re-evaluate the released checkpoints
    python reproduce.py table5 --train     # retrain from scratch (GPU; hours to days)
    python reproduce.py all                # every no-training check

Each item has up to three modes:
  default   recompute the paper's numbers from the released per-run results
  --eval    evaluate released checkpoints / pretrained models (needs the dataset)
  --train   run the full training protocol (GPU)
Extra arguments after `--` are passed to the underlying script.
"""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable

ITEMS = {
    "smoke": {
        "what": "imports, forward/backward, exact identities (CPU, seconds)",
        "default": ["scripts/smoke_test.py"],
    },
    "fig3": {
        "what": "Fig. 3: all four panels from the released results; checks the paper figure",
        "default": ["scripts/aggregate_results.py fig3a fig3b fig3c fig3d --check",
                    "scripts/verify_reproduction.py", "scripts/make_figures.py"],
    },
    "fig3a": {
        "what": "Fig. 3(a): ResMLP width scan, CIFAR-10",
        "default": ["scripts/aggregate_results.py fig3a --check"],
        "eval": ["scripts/eval_checkpoints.py fig3a"],
        "train": ["scripts/train_fig3ab_grid.py --panels a --seeds 42 1337 2024"],
    },
    "fig3b": {
        "what": "Fig. 3(b): ResNet depth scan, CIFAR-10",
        "default": ["scripts/aggregate_results.py fig3b --check"],
        "eval": ["scripts/eval_checkpoints.py fig3b"],
        "train": ["scripts/train_fig3ab_grid.py --panels b --seeds 42 1337 2024"],
    },
    "fig3c": {
        "what": "Fig. 3(c) and the Appendix D ablation: DeepSpeech2 on AN4",
        "default": ["scripts/aggregate_results.py fig3c"],
        "eval": ["scripts/download_checkpoints.py fig3c fig3d_ds2",
                 "experiments/fig3c_ds2_an4/eval_checkpoints.py"],
        "train": ["experiments/fig3c_ds2_an4/train_seeds.py"],
    },
    "fig3d": {
        "what": "Fig. 3(d) and the App. D sensitivity grid: training-step speedup",
        "default": ["scripts/aggregate_results.py fig3d --check"],
        "train": ["bash:experiments/fig3d_cifar_speedup/run_seeds.sh",
                  "note:MambaMIM and DS2 bars: see experiments/fig3d_mambamim/README.md and "
                  "experiments/fig3c_ds2_an4/README.md, then run scripts/speedup_from_logs.py"],
    },
    "table4": {
        "what": "Table 4: conversion of pretrained CNNs, ViT, LSTM, GRU without fine-tuning",
        "default": ["experiments/table4_rnn_conversion/rnn_conversion.py"],
        "eval": ["scripts/run_table4.py"],
    },
    "table5": {
        "what": "Table 5: VGG-BN depth scan (CIFAR-10) and ResMLP width scan (SVHN)",
        "default": ["scripts/aggregate_results.py table5"],
        "train": ["experiments/table5_vgg_svhn/train_grid.py",
                  "note:SVHN half: experiments/fig3a_resmlp_width/train.py --dataset svhn "
                  "(see experiments/table5_vgg_svhn/README.md)"],
    },
    "table6": {
        "what": "Tables 6 and 7: exact TG conversion of SmolLM-135M, TinyLlama-1.1B, GPT-2",
        "eval": ["experiments/table6_llm_conversion/convert_and_eval.py "
                 "--models smollm_135m tinyllama gpt2 --also_swap_act"],
    },
}
ALL_DEFAULT = ["smoke", "fig3", "table4", "table5"]


def run(step: str, extra: list[str]) -> int:
    if step.startswith("note:"):
        print(f"  note: {step[5:]}")
        return 0
    if step.startswith("bash:"):
        cmd = ["bash", step[5:]]
    else:
        cmd = [PY, *shlex.split(step)]
    cmd += extra
    print(f"\n$ {' '.join(cmd[1:] if cmd[0] == PY else cmd)}", flush=True)
    return subprocess.call(cmd, cwd=str(ROOT))


def listing() -> None:
    print(__doc__)
    print(f"{'item':8s} {'modes':24s} description")
    for name, item in ITEMS.items():
        modes = ", ".join(m if m == "default" else f"--{m}" for m in ("default", "eval", "train") if m in item)
        print(f"{name:8s} {modes:24s} {item['what']}")


def main() -> int:
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("item", nargs="?")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--eval", action="store_true")
    mode.add_argument("--train", action="store_true")
    ap.add_argument("-h", "--help", action="store_true")
    args = ap.parse_args(argv)
    if args.help or not args.item:
        listing()
        return 0
    names = ALL_DEFAULT if args.item == "all" else [args.item]
    rc = 0
    for name in names:
        if name not in ITEMS:
            print(f"unknown item {name!r}; run `python reproduce.py` for the list")
            return 2
        m = "eval" if args.eval else "train" if args.train else "default"
        steps = ITEMS[name].get(m)
        if steps is None:
            avail = [k for k in ("default", "eval", "train") if k in ITEMS[name]]
            print(f"{name}: no {m} mode (available: {', '.join(avail)})")
            rc = rc or 2
            continue
        for step in steps:
            rc = run(step, extra if step is steps[-1] else []) or rc
    return rc


if __name__ == "__main__":
    sys.exit(main())
