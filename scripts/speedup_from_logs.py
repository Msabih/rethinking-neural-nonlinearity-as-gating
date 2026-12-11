#!/usr/bin/env python
"""Rebuild data/results/fig3d_speedup.json (Fig. 3(d)) from fresh training logs.

Reads the per-eval curves of the four model-dataset pairs (3 seeds each) and computes
the training-step speedup:
  converged level = mean of the baseline metric over its last 6 evaluations
  both curves smoothed with a centred rolling window of 3
  speedup = baseline first crossing / TG first crossing  (<= for WER, >= otherwise)

Inputs (override with the environment variables in brackets):
  CIFAR   experiments/fig3d_cifar_speedup/logs/{c10_silu,c10_tgk2,c100_gelu,c100_tgk2}_*.jsonl  [CIFAR_LOGS_DIR]
  Mamba   experiments/fig3d_mambamim/results/mamba_{silu,tgk2}_s{0,1,2}_eval.json             [MAMBA_RES_DIR]
  DS2     experiments/fig3c_ds2_an4/results/results_scratch.json                              [DS2_RES]

    python scripts/speedup_from_logs.py                 # writes repro_outputs/fig3d_speedup.json
    python scripts/speedup_from_logs.py --out data/results/fig3d_speedup.json
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
LOGS_CIFAR = Path(os.environ.get('CIFAR_LOGS_DIR', REPO / 'experiments' / 'fig3d_cifar_speedup' / 'logs'))
MAMBA_RES = Path(os.environ.get('MAMBA_RES_DIR', REPO / 'experiments' / 'fig3d_mambamim' / 'results'))
DS2_RES = Path(os.environ.get('DS2_RES', REPO / 'experiments' / 'fig3c_ds2_an4' / 'results' / 'results_scratch.json'))


# ── methodology-1 helpers ─────────────────────────────────────────────────

def smoothed(arr, w=3):
    a = np.array(arr, dtype=float)
    return [float(a[max(0, i - w // 2): i + w // 2 + 1].mean())
            for i in range(len(a))]

def first_above(arr, target):
    return next((i + 1 for i, v in enumerate(arr) if v >= target), None)

def first_below(arr, target):
    return next((i + 1 for i, v in enumerate(arr) if v <= target), None)


# ── per-experiment loaders ────────────────────────────────────────────────

def load_jsonl_acc(p: Path):
    """Per-epoch test accuracy from a fig3d_cifar_speedup/train.py log."""
    out = []
    with open(p) as f:
        for line in f:
            d = json.loads(line)
            if d.get('event') == 'epoch' and 'test_acc' in d:
                out.append(d['test_acc'])
    return out


def cifar_seed_data(baseline_files, recipe_files):
    """3 seeds × (per-epoch baseline_acc, recipe_acc) — higher is better."""
    seeds_data = []
    speedups = []
    for s, (bf, rf) in enumerate(zip(baseline_files, recipe_files)):
        b = load_jsonl_acc(bf); r = load_jsonl_acc(rf)
        b_sm = smoothed(b, 3); r_sm = smoothed(r, 3)
        b_conv = float(np.mean(b[-6:]))
        b_e = first_above(b_sm, b_conv); r_e = first_above(r_sm, b_conv)
        sp = b_e / r_e if (b_e and r_e) else None
        if sp: speedups.append(sp)
        seeds_data.append({
            "seed": s,
            "baseline_curve_per_epoch": b,
            "recipe_curve_per_epoch": r,
            "baseline_smoothed_per_epoch": b_sm,
            "recipe_smoothed_per_epoch": r_sm,
            "baseline_converged_acc": b_conv,
            "epoch_baseline_first_cross": b_e,
            "epoch_recipe_first_cross": r_e,
            "speedup": sp,
        })
    return seeds_data, speedups


def mamba_seed_data():
    """3 seeds of MambaMIM (silu vs tgk2 uniform c2=-0.05) on multi-class dice."""
    seeds_data = []
    speedups = []
    for s in [0, 1, 2]:
        silu = json.load(open(MAMBA_RES / f'mamba_silu_s{s}_eval.json'))
        tgk2 = json.load(open(MAMBA_RES / f'mamba_tgk2_s{s}_eval.json'))
        b_steps = [d['step'] for d in silu]; b_mc = [d['multiclass_dice'] for d in silu]
        r_steps = [d['step'] for d in tgk2]; r_mc = [d['multiclass_dice'] for d in tgk2]
        b_sm = smoothed(b_mc, 3); r_sm = smoothed(r_mc, 3)
        b_conv = float(np.mean(b_mc[-6:]))
        b_idx = next((i for i, v in enumerate(b_sm) if v >= b_conv), None)
        r_idx = next((i for i, v in enumerate(r_sm) if v >= b_conv), None)
        b_step = silu[b_idx]['step'] if b_idx is not None else None
        r_step = tgk2[r_idx]['step'] if r_idx is not None else None
        sp = b_step / r_step if (b_step and r_step) else None
        if sp: speedups.append(sp)
        seeds_data.append({
            "seed": s,
            "baseline_steps": b_steps,
            "baseline_mc_dice": b_mc,
            "baseline_smoothed_mc_dice": b_sm,
            "recipe_steps": r_steps,
            "recipe_mc_dice": r_mc,
            "recipe_smoothed_mc_dice": r_sm,
            "step_baseline_first_cross": b_step,
            "step_recipe_first_cross": r_step,
            "baseline_converged_mc_dice": b_conv,
            "speedup": sp,
        })
    return seeds_data, speedups


def ds2_seed_data():
    """3 seeds of DS2-AN4 (std vs L4 — full s,c,τ,θ learnable per LSTM gate).
    Metric is val WER (lower is better)."""
    d = json.load(open(DS2_RES))

    def trim_val(key, n=50):
        return [h['val_wer'] for h in d[key]['history'][:n]]

    seeds_data = []
    speedups = []
    seed_keys = [
        (42, 'scratch_std_h192_L5',    'scratch_tgl_h192_L5_tglscale0.25_L4'),
        (0,  'scratch_std_h192_L5_s0', 'scratch_tgl_h192_L5_tglscale0.25_L4_s0'),
        (1,  'scratch_std_h192_L5_s1', 'scratch_tgl_h192_L5_tglscale0.25_L4_s1'),
    ]
    for sd, sk, rk in seed_keys:
        b = trim_val(sk); r = trim_val(rk)
        b_sm = smoothed(b, 3); r_sm = smoothed(r, 3)
        b_conv = float(np.mean(b[-6:]))
        b_e = first_below(b_sm, b_conv); r_e = first_below(r_sm, b_conv)
        sp = b_e / r_e if (b_e and r_e) else None
        if sp: speedups.append(sp)
        seeds_data.append({
            "seed": sd,
            "baseline_curve_per_epoch_val_wer": b,
            "recipe_curve_per_epoch_val_wer": r,
            "baseline_smoothed_per_epoch": b_sm,
            "recipe_smoothed_per_epoch": r_sm,
            "baseline_converged_val_wer": b_conv,
            "epoch_baseline_first_below": b_e,
            "epoch_recipe_first_below": r_e,
            "speedup": sp,
            "baseline_test_wer": d[sk]['test']['wer'],
            "recipe_test_wer": d[rk]['test']['wer'],
        })
    return seeds_data, speedups


def summary(speedups):
    return {"per_seed_speedup": speedups,
            "mean": float(np.mean(speedups)),
            "std_sample": float(np.std(speedups, ddof=1)),       # reported in the paper
            "std_population": float(np.std(speedups)),
            "n":    len(speedups)}


# ── main ──────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=REPO / 'repro_outputs' / 'fig3d_speedup.json')
    args = ap.parse_args()
    # CIFAR-10: TGK2-c2neg vs SiLU
    silu_c10 = [LOGS_CIFAR / f'c10_silu_silu_lr1e-03_s{s}.jsonl' for s in range(3)]
    tgk2_c10 = [LOGS_CIFAR / f'c10_tgk2_tgk2_lr1e-03_s{s}.jsonl' for s in range(3)]
    c10_seeds, c10_sps = cifar_seed_data(silu_c10, tgk2_c10)

    # CIFAR-100: TGK2-c2neg vs GELU
    gelu_c100 = [LOGS_CIFAR / f'c100_gelu_gelu_lr1e-03_s{s}.jsonl' for s in range(3)]
    tgk2_c100 = [LOGS_CIFAR / f'c100_tgk2_tgk2_lr1e-03_s{s}.jsonl' for s in range(3)]
    c100_seeds, c100_sps = cifar_seed_data(gelu_c100, tgk2_c100)

    # MambaMIM-Hippocampus: TGK2 uniform c2=-0.05 vs SiLU
    mam_seeds, mam_sps = mamba_seed_data()

    # DS2-AN4: TGL-L4 (full s,c,τ,θ on LSTM gates) vs std LSTM
    ds2_seeds, ds2_sps = ds2_seed_data()

    data = {
        "metadata": {
            "title": "Training-step speedup of TG vs standard activations, 3 seeds (Fig. 3d)",
            "methodology": (
                "For each (dataset, seed): "
                "(1) baseline 'converged level' = mean of baseline metric over the last 6 evals/epochs; "
                "(2) both trajectories smoothed with rolling-3-window mean; "
                "(3) speedup = baseline first-smoothed-crossing / recipe first-smoothed-crossing. "
                "Same metric for both methods."
            ),
            "x_unit_per_dataset": {
                "cifar10": "epoch (1..30)",
                "cifar100": "epoch (1..30)",
                "mamba_hippocampus": "training step (eval every 500)",
                "ds2_an4": "epoch (1..50)",
            },
            "seeds_used": {"cifar": [0, 1, 2], "mamba": [0, 1, 2], "ds2_an4": [42, 0, 1]},
            "reproduction": {
                "cifar": "bash experiments/fig3d_cifar_speedup/run_seeds.sh",
                "mamba": ("python experiments/fig3d_mambamim/train.py --activation {silu,tgk2} --steps 30000 "
                          "--act-lr-scale 4 --c2-uniform -0.05 --augment --lr-schedule cosine --lr-warmup 500 "
                          "--seed N --tag mamba_{silu,tgk2}_sN"),
                "ds2_an4": ("python experiments/fig3c_ds2_an4/train.py --kind {std,tgl} --H 192 --epochs 50 "
                            "[--L4 --tgl_lr_scale 0.25] --seed N"),
                "build": "python scripts/speedup_from_logs.py",
            },
        },
        "experiments": {
            "cifar10_tgk2_c2neg_vs_silu": {
                "dataset": "CIFAR-10",
                "model": "CNN-3block (~2.2M params, 7 activation layers)",
                "baseline_activation": "SiLU",
                "recipe": "TGK2 c2neg (depth-graded c2 schedule)",
                "lr": 1e-3, "epochs": 30, "batch_size": 256,
                "optimizer": "AdamW", "weight_decay": 1e-4,
                "act_lr_scale": 4.0,
                "c2_schedule": "0,0,0,-0.05,-0.1,-0.1,-0.1",
                "tau_init": 1.702,
                "metric": "test top-1 accuracy",
                "seeds": c10_seeds,
                "speedup_summary": summary(c10_sps),
            },
            "cifar100_tgk2_c2neg_vs_gelu": {
                "dataset": "CIFAR-100",
                "model": "CNN-3block (~2.2M params, 7 activation layers)",
                "baseline_activation": "GELU",
                "recipe": "TGK2 c2neg (depth-graded c2 schedule)",
                "lr": 1e-3, "epochs": 30, "batch_size": 256,
                "optimizer": "AdamW", "weight_decay": 1e-4,
                "act_lr_scale": 4.0,
                "c2_schedule": "0,0,0,-0.05,-0.1,-0.1,-0.1",
                "tau_init": 1.702,
                "metric": "test top-1 accuracy",
                "seeds": c100_seeds,
                "speedup_summary": summary(c100_sps),
            },
            "mamba_hippocampus_tgk2_vs_silu": {
                "dataset": "MSD Task04 Hippocampus (3D medical seg, 208 train / 52 val)",
                "model": "MambaMIM hybird (Mamba+CNN U-Net, 41.8M params, 24 activation modules)",
                "baseline_activation": "SiLU (default MambaMIM throughout)",
                "recipe": "TGK2 K=2 uniform (c2_uniform=-0.05) — all 24 activations swapped",
                "lr": 1e-4, "steps": 30000, "img_size": 64, "batch_size": 1,
                "optimizer": "AdamW", "weight_decay": 0.0,
                "act_lr_scale": 4.0, "c2_init": -0.05,
                "augmentation": "flip + 90° rotation + intensity gamma/scale",
                "lr_schedule": "cosine, 500-step warmup",
                "ema_decay": 0.9999,
                "metric": "multi-class dice (mean over hippocampus head + body)",
                "seeds": mam_seeds,
                "speedup_summary": summary(mam_sps),
            },
            "ds2_an4_l4_vs_std": {
                "dataset": "AN4 (CMU census-style, 853 train / 95 val / 130 test, 16 kHz mono)",
                "model": "DeepSpeech2 (2-layer CNN spectrogram + 5-layer bi-LSTM, CTC, ~5.0M params)",
                "baseline_activation": "standard nn.LSTM gates (Sigmoid/Tanh)",
                "recipe": "TGL-L4: per-unit (s, c, τ, θ) on EVERY LSTM gate (Triton-fused)",
                "lr": 3e-4, "tgl_lr_scale": 0.25,
                "tgl_lr": 7.5e-5, "tgl_weight_decay": 0.0, "main_weight_decay": 1e-5,
                "epochs": 50, "batch_size": 8,
                "optimizer": "AdamW", "lr_schedule": "ExponentialLR(gamma=0.99)",
                "gradient_clip": 400.0,
                "metric": "validation Word Error Rate (lower is better)",
                "speedup_direction": ("lower-is-better metric; speedup = "
                                      "baseline_first_below_target / recipe_first_below_target"),
                "params_per_unit": "5 gates × (s, c, τ, θ) × 2 directions = 40 scalars per LSTM-unit",
                "seeds": ds2_seeds,
                "speedup_summary": summary(ds2_sps),
            },
        },
        "headline_table": {
            "cifar10_vs_silu":      summary(c10_sps),
            "cifar100_vs_gelu":     summary(c100_sps),
            "mamba_hippo_vs_silu":  summary(mam_sps),
            "ds2_an4_l4_vs_std":    summary(ds2_sps),
        },
    }

    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"wrote {out}")
    print(f"size: {out.stat().st_size:,} bytes\n")
    print("Headline:")
    for k, v in data['headline_table'].items():
        print(f"  {k:30s}: {v['mean']:.2f}× ± {v['std_sample']:.2f}  (n={v['n']}, "
              f"per-seed: {[f'{s:.2f}' for s in v['per_seed_speedup']]})")


if __name__ == '__main__':
    main()
