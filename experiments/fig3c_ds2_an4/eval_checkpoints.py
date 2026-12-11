#!/usr/bin/env python3
"""Evaluate the DeepSpeech2 / AN4 checkpoints of Fig. 3(c), Fig. 3(d) and Appendix D.

    python scripts/download_checkpoints.py fig3c fig3d_ds2
    python experiments/fig3c_ds2_an4/make_manifests.py      # once, needs $AN4_DIR
    python experiments/fig3c_ds2_an4/eval_checkpoints.py

Checkpoint names encode the configuration: `std` = standard LSTM, `tgl` = TG_A;
`_L4` = per-gate (s, c), i.e. the multiplicative variant of the Appendix D ablation;
`_tglscaleX` = TG learning-rate scale; `_sN` = seed N (no suffix: seed 42).
Runs on GPU or CPU (CPU uses the pure-PyTorch TG-LSTM loop instead of Triton).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch

THIS = Path(__file__).resolve().parent
ROOT = THIS.parent.parent
sys.path.insert(0, str(THIS))
sys.path.insert(0, str(ROOT))

import train as ds2  # noqa: E402

# Published test WER (%) of the seed-42 checkpoints: Fig. 3(c) seed 42 and Appendix D.
PAPER = {
    ("std", 128, False): 19.53, ("std", 192, False): 15.91, ("std", 256, False): 13.45, ("std", 512, False): 11.77,
    ("tgl", 128, False): 15.01, ("tgl", 192, False): 13.07, ("tgl", 256, False): 12.29, ("tgl", 512, False): 10.35,
    ("tgl", 128, True): 16.82, ("tgl", 192, True): 15.52, ("tgl", 256, True): 13.58, ("tgl", 512, True): 12.42,
}


def parse_name(fn: str) -> dict:
    m = re.match(r"scratch_(std|tgl)_h(\d+)_L(\d+)(.*)\.pt$", fn)
    kind, H, L, rest = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
    seed = re.search(r"_s(\d+)$", rest)
    return {"kind": kind, "hidden_size": H, "hidden_layers": L, "K": 2 if "_K2" in rest else 1,
            "l4": "_L4" in rest, "perconn": "_perconn" in rest, "seed": int(seed.group(1)) if seed else 42}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt-dirs", nargs="+", type=Path,
                    default=[ROOT / "data/checkpoints/fig3c_ds2_an4", ROOT / "data/checkpoints/fig3d_ds2_an4"])
    ap.add_argument("--val", action="store_true", help="also report validation WER")
    ap.add_argument("--out", type=Path, help="write results as JSON")
    args = ap.parse_args()

    files = sorted({f for d in args.ckpt_dirs for f in d.glob("*.pt")}, key=lambda f: (f.parent.name, f.name))
    if not files:
        print("no checkpoints found; run scripts/download_checkpoints.py fig3c fig3d_ds2")
        return 1
    test = ds2.make_loader(ds2.TEST_MFST)
    val = ds2.make_loader(ds2.VAL_MFST) if args.val else None
    results = {}
    print(f"{'checkpoint':58s} {'test WER':>9s} {'paper':>7s}" + (f" {'val WER':>8s}" if val else ""))
    for f in files:
        cfg = parse_name(f.name)
        blob = torch.load(f, map_location="cpu", weights_only=False)
        model = ds2.make_ds2(hidden_size=cfg["hidden_size"], hidden_layers=cfg["hidden_layers"],
                             kind=cfg["kind"], K=cfg["K"], perconn=cfg["perconn"], l4=cfg["l4"])
        model.load_state_dict(blob.get("state_dict", blob))
        with torch.no_grad():
            t = ds2.evaluate(model, test)
            v = ds2.evaluate(model, val) if val else None
        ref = PAPER.get((cfg["kind"], cfg["hidden_size"], cfg["l4"])) if cfg["seed"] == 42 else None
        key = f"{f.parent.name}/{f.name}"
        results[key] = {**cfg, "test_wer": t["wer"], "test_cer": t["cer"], "paper_test_wer": ref,
                        **({"val_wer": v["wer"], "val_cer": v["cer"]} if v else {})}
        line = f"{key:58s} {t['wer']:9.2f} {ref if ref is not None else '—':>7}"
        print(line + (f" {v['wer']:8.2f}" if v else ""), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
