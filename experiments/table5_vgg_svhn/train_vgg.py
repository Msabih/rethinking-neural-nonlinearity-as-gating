#!/usr/bin/env python
"""Table 5 (left): VGG-BN depth scan on CIFAR-10, a second architecture without residuals.

Without skip connections depth is architecturally expensive, so this tests the
depth-reduction claim of Fig. 3(b) on a harder topology. The recipe is the Fig. 3(b)
recipe unchanged: SGD momentum 0.9, lr 0.1, weight decay 1e-4,
CosineAnnealingLR(T_max = epochs), 200 epochs, batch 128, AMP; gate parameters
(theta, log_tau) at lr x 0.01 with no weight decay; RandomCrop(32, 4) + horizontal flip.

As in Fig. 3(b), the stem convolution stays a plain Conv2d + ReLU (gating a
3-channel input buys nothing), and TG_W K=2 doubles the parameter count; the table
therefore reports parameters next to every accuracy.

    python experiments/table5_vgg_svhn/train_vgg.py --arm relu --depth 16 --seed 42
    python experiments/table5_vgg_svhn/train_vgg.py --arm tgw  --depth 8  --seed 42
The full 3-seed grid is driven by train_grid.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import datasets, transforms

THIS = Path(__file__).resolve().parent
SUB = THIS.parent
sys.path.insert(0, str(SUB))

from models.vgg_tgl import vgg_relu, vgg_tgl  # noqa: E402

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2023, 0.1994, 0.2010)
OUT = THIS / "results"


def get_loaders(bs, data_dir):
    tr = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD)])
    te = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(CIFAR_MEAN, CIFAR_STD)])
    trs = datasets.CIFAR10(data_dir, train=True, download=True, transform=tr)
    tes = datasets.CIFAR10(data_dir, train=False, download=True, transform=te)
    return (torch.utils.data.DataLoader(trs, batch_size=bs, shuffle=True,
                                        num_workers=4, pin_memory=True, drop_last=True),
            torch.utils.data.DataLoader(tes, batch_size=bs, shuffle=False,
                                        num_workers=4, pin_memory=True))


def train_epoch(model, loader, opt, crit, dev, scaler):
    model.train()
    tot = cor = n = 0
    for x, y in loader:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        opt.zero_grad()
        with torch.amp.autocast('cuda'):
            out = model(x); loss = crit(out, y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        tot += loss.item() * y.size(0)
        cor += out.argmax(1).eq(y).sum().item(); n += y.size(0)
    return tot / n, 100.0 * cor / n


@torch.no_grad()
def evaluate(model, loader, crit, dev):
    model.eval()
    tot = cor = n = 0
    for x, y in loader:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.amp.autocast('cuda'):
            out = model(x); loss = crit(out, y)
        tot += loss.item() * y.size(0)
        cor += out.argmax(1).eq(y).sum().item(); n += y.size(0)
    return tot / n, 100.0 * cor / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=["relu", "tgw"], required=True)
    p.add_argument("--depth", type=int, required=True,
                   choices=list(range(6, 17)))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--K", type=int, default=2)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--gate_lr_scale", type=float, default=0.01)
    p.add_argument("--tau_init", type=float, default=1.0)
    p.add_argument("--width", type=int, default=32,
                   help="uniform channel width (paper: 32, the capacity-limited regime; "
                        "at width 128 CIFAR-10 saturates near 94%% for depths 12-16).")
    p.add_argument("--data_dir", type=str, default="./data")
    p.add_argument("--no-compile", action="store_true")
    a = p.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda")

    model = (vgg_relu(a.depth, width=a.width) if a.arm == "relu"
             else vgg_tgl(a.depth, K=a.K, tau_init=a.tau_init,
                          gating_mode="per_channel", width=a.width)).to(dev)
    n_par = sum(q.numel() for q in model.parameters())
    name = (f"vgg{a.depth}_w{a.width}_{a.arm}"
            + (f"_K{a.K}" if a.arm == "tgw" else "")
            + (f"_s{a.seed}" if a.seed != 42 else ""))
    print(f"[{name}] depth={a.depth} width={a.width} conv={model.n_conv()} arm={a.arm} "
          f"params={n_par:,}", flush=True)

    trl, tel = get_loaders(a.batch_size, a.data_dir)

    gate = [q for n_, q in model.named_parameters()
            if 'theta' in n_ or 'log_tau' in n_]
    rest = [q for n_, q in model.named_parameters()
            if 'theta' not in n_ and 'log_tau' not in n_]
    groups = [{"params": rest, "lr": a.lr, "weight_decay": a.wd}]
    if gate:
        # No weight decay on gate params -- do not regularise theta/tau to zero.
        groups.append({"params": gate, "lr": a.lr * a.gate_lr_scale,
                       "weight_decay": 0.0})
    opt = optim.SGD(groups, momentum=0.9)
    sched = CosineAnnealingLR(opt, T_max=a.epochs)
    crit = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cuda')
    net = model if a.no_compile else torch.compile(model)

    best, hist, t0 = 0.0, [], time.time()
    for ep in range(1, a.epochs + 1):
        trl_loss, trl_acc = train_epoch(net, trl, opt, crit, dev, scaler)
        te_loss, te_acc = evaluate(net, tel, crit, dev)
        sched.step()
        best = max(best, te_acc)
        hist.append({"epoch": ep, "train_loss": trl_loss, "train_acc": trl_acc,
                     "test_loss": te_loss, "test_acc": te_acc,
                     "lr": opt.param_groups[0]["lr"], "elapsed": time.time() - t0})
        if ep % 10 == 0 or ep == 1:
            print(f"[{name}] ep {ep:3d}/{a.epochs} train {trl_acc:6.2f} "
                  f"test {te_acc:6.2f} best {best:6.2f} ({time.time()-t0:.0f}s)",
                  flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    res = {"name": name, "arm": a.arm, "depth": a.depth, "width": a.width, "n_conv": model.n_conv(),
           "K": a.K if a.arm == "tgw" else None, "seed": a.seed,
           "params": n_par, "epochs": a.epochs, "best_test_acc": best,
           "final_test_acc": hist[-1]["test_acc"],
           "elapsed_s": time.time() - t0, "history": hist,
           "recipe": {"lr": a.lr, "wd": a.wd, "batch": a.batch_size,
                      "gate_lr_scale": a.gate_lr_scale, "sched": "cosine",
                      "opt": "SGD momentum 0.9", "source": "Fig. 3(b) unchanged"}}
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=2))
    print(f"[{name}] DONE best_test_acc {best:.2f} params {n_par:,} "
          f"({(time.time()-t0)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
