#!/usr/bin/env python3
"""Evaluate the released checkpoints and compare with the recorded results.

    python scripts/eval_checkpoints.py fig3a            # ResMLP width scan (CIFAR-10 test)
    python scripts/eval_checkpoints.py fig3b            # ResNet depth scan (CIFAR-10 test)
    python scripts/eval_checkpoints.py fig3a fig3b --device cpu --data-dir ~/data/cifar10

Fig. 3(a)/(b) checkpoints ship with the repository (seed 42 of the three seeds per
point). For the DeepSpeech2 checkpoints of Fig. 3(c)/(d) use
experiments/fig3c_ds2_an4/eval_checkpoints.py.

Expected agreement: identical accuracy on GPU; on CPU one or two of the 10,000
test images can flip, i.e. differences of 0.01-0.02 pt.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.resmlp import ResMLP  # noqa: E402
from models.resmlp_tgl import ResMLP_TGL  # noqa: E402
from models.resnet import ResNet, BasicBlock  # noqa: E402
from models.resnet_tgl import resnet_tgl, BLOCKS_MAP  # noqa: E402

CKPT = ROOT / "data" / "checkpoints"
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
# The two trainers normalise with different (both common) CIFAR-10 std values;
# evaluation must use the one each checkpoint was trained with.
CIFAR_STD = {"fig3a": (0.2470, 0.2435, 0.2616), "fig3b": (0.2023, 0.1994, 0.2010)}
FOLDER = {"fig3a": "fig3a_resmlp_cifar10", "fig3b": "fig3b_resnet_cifar10"}
RUNS = {"fig3a": "fig3a_resmlp_runs.json", "fig3b": "fig3b_resnet_runs.json"}


def build_resmlp(name: str):
    m = re.match(r"resmlp_(relu|tgl)_K(\d+)_h([\d.]+)(?:_(perconn|perweight))?_best\.pt", name)
    kind, K, h, variant = m.group(1), int(m.group(2)), float(m.group(3)), m.group(4)
    common = dict(in_channels=3, out_channels=10, img_size=32, patch_size=4, embed_dim=96,
                  hidden_factor=h, nlayers=4)
    if kind == "relu":
        return ResMLP(**common), ("ReLU", h)
    meth = {"perconn": "TGL_perconn", "perweight": "TGL_perweight"}.get(variant, "TGL_module")
    return ResMLP_TGL(**common, K=K, per_connection=variant == "perconn",
                      per_weight=variant == "perweight"), (meth, h)


def build_resnet(name: str):
    m = re.match(r"(relu|tgl)_(?:K(\d+)_)?(perconn_)?d(\d+)_best\.pt", name)
    kind, K, perconn, depth = m.group(1), m.group(2), m.group(3), int(m.group(4))
    if kind == "relu":
        return ResNet(BasicBlock, BLOCKS_MAP[depth]), ("ReLU", depth)
    K = int(K or 2)
    meth = f"TGL_K{K}" + ("_perconn" if perconn else "")
    return resnet_tgl(depth, K=K, tau_init=1.0,
                      gating_mode="per_channel" if perconn else "module"), (meth, depth)


def expected(fig: str) -> dict:
    cells = json.loads((ROOT / "data" / "results" / RUNS[fig]).read_text())["cells"]
    key = "h" if fig == "fig3a" else "depth"
    return {(c["method"], c[key]): c["seeds"]["42"]["best_acc"] for c in cells.values() if "42" in c["seeds"]}


@torch.no_grad()
def accuracy(model, loader, device) -> float:
    model.eval().to(device)
    correct = total = 0
    for x, y in loader:
        correct += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
        total += y.numel()
    return 100.0 * correct / total


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("figures", nargs="*", choices=["fig3a", "fig3b"], default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--data-dir", default=os.environ.get("CIFAR10_DIR", str(ROOT / "data" / "cifar10")))
    ap.add_argument("--batch-size", type=int, default=500)
    ap.add_argument("--out", type=Path, help="write results as JSON")
    args = ap.parse_args()

    results, worst = {}, 0.0
    for fig in args.figures or ["fig3a", "fig3b"]:
        tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(CIFAR_MEAN, CIFAR_STD[fig])])
        test = datasets.CIFAR10(args.data_dir, train=False, download=True, transform=tf)
        loader = DataLoader(test, batch_size=args.batch_size, shuffle=False, num_workers=2)
        ref = expected(fig)
        builder = build_resmlp if fig == "fig3a" else build_resnet
        print(f"\n{fig}: {'checkpoint':42s} {'ours':>7s} {'recorded':>9s} {'diff':>6s}")
        for ck in sorted((CKPT / FOLDER[fig]).glob("*.pt")):
            model, cell = builder(ck.name)
            sd = torch.load(ck, map_location="cpu", weights_only=True)
            model.load_state_dict(sd.get("state_dict", sd))
            acc = accuracy(model, loader, args.device)
            want = ref.get(cell)
            diff = acc - want if want is not None else float("nan")
            worst = max(worst, abs(diff)) if want is not None else worst
            results[f"{fig}/{ck.name}"] = {"accuracy": acc, "recorded_seed42": want}
            rec = f"{want:9.2f}" if want is not None else f"{'—':>9}"
            print(f"      {ck.name:42s} {acc:7.2f} {rec} {diff:+6.2f}")
    print(f"\nlargest |difference| to the recorded seed-42 value: {worst:.2f} pt")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
