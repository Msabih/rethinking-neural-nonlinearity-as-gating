"""Single training run: one (activation, lr, seed) combination on CIFAR-10.

Logs train loss + grad norm every 100 steps and test acc every epoch to a JSONL
file. Marks divergence when loss > 10 or NaN. Writes a summary record to
`logs/summary.jsonl` on completion (one line per run).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

from model import CIFARNet, count_params

THIS = Path(__file__).parent
LOGS = THIS / "logs"
LOGS.mkdir(exist_ok=True)
SUMMARY = LOGS / "summary.jsonl"

import os
CIFAR_ROOT = os.environ.get(
    "CIFAR_ROOT", os.path.expanduser("~/.cache/torch/cifar"))

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
CIFAR100_MEAN = (0.5071, 0.4865, 0.4409)
CIFAR100_STD = (0.2673, 0.2564, 0.2762)
CIFAR_MEAN = CIFAR10_MEAN  # back-compat
CIFAR_STD = CIFAR10_STD


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loaders(batch_size: int, data_seed: int = 0, dataset: str = "cifar10"):
    if dataset == "cifar10":
        mean, std = CIFAR10_MEAN, CIFAR10_STD
        DS = torchvision.datasets.CIFAR10
    elif dataset == "cifar100":
        mean, std = CIFAR100_MEAN, CIFAR100_STD
        DS = torchvision.datasets.CIFAR100
    else:
        raise ValueError(f"unknown dataset: {dataset}")
    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    test_tf = T.Compose([
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    train_set = DS(root=CIFAR_ROOT, train=True, download=True, transform=train_tf)
    test_set = DS(root=CIFAR_ROOT, train=False, download=True, transform=test_tf)

    g = torch.Generator()
    g.manual_seed(data_seed)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=4, pin_memory=True, drop_last=True, generator=g,
        persistent_workers=True,
    )
    test_loader = DataLoader(
        test_set, batch_size=512, shuffle=False,
        num_workers=2, pin_memory=True, persistent_workers=True,
    )
    return train_loader, test_loader


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x)
        pred = logits.argmax(1)
        correct += (pred == y).sum().item()
        total += y.numel()
    model.train()
    return correct / total


def grad_norm(model) -> float:
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += float(p.grad.detach().pow(2).sum().item())
    return math.sqrt(total)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--activation", required=True,
                    choices=["gelu", "tgk2", "relu", "silu", "tanh"])
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--tag", type=str, default="phase1")
    ap.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "cifar100"])
    ap.add_argument("--tau-init", type=float, default=1.702)
    ap.add_argument("--diverge-threshold", type=float, default=100.0)
    ap.add_argument("--gsr-lambda", type=float, default=0.0,
                    help="gate-saturation reg coefficient (TGK2 only)")
    ap.add_argument("--ema-theta", action="store_true",
                    help="track theta as EMA of input mean (TGK2 only)")
    ap.add_argument("--s2-init", type=float, default=1.0,
                    help="initial value for TGK2 right-branch slope (s2). <1 bounds the activation slope.")
    ap.add_argument("--s2-schedule", type=str, default="",
                    help="comma-separated per-activation s2 values, applied in forward order (overrides --s2-init).")
    ap.add_argument("--scheduler", type=str, default="none",
                    choices=["none", "onecycle"],
                    help="LR schedule. onecycle uses --lr as peak.")
    ap.add_argument("--act-lr-scale", type=float, default=1.0,
                    help="LR multiplier for TGK2 activation params (τ, θ, s, c). 1.0 = same as weights.")
    ap.add_argument("--tau-schedule", type=str, default="",
                    help="comma-separated per-activation tau values, applied in forward order.")
    ap.add_argument("--theta-schedule", type=str, default="",
                    help="comma-separated per-activation theta values.")
    ap.add_argument("--s1-schedule", type=str, default="",
                    help="comma-separated per-activation s1 values.")
    ap.add_argument("--c2-schedule", type=str, default="",
                    help="comma-separated per-activation c2 values.")
    ap.add_argument("--s1-init", type=float, default=0.0,
                    help="initial value for TGK2 left-branch slope (s1).")
    ap.add_argument("--c1-init", type=float, default=0.0)
    ap.add_argument("--c2-init", type=float, default=0.0)
    ap.add_argument("--theta-init", type=float, default=0.0)
    ap.add_argument("--freeze", type=str, default="",
                    help="comma-separated TGK2 params to freeze: any of {s1,s2,c1,c2,theta,log_tau}")
    ap.add_argument("--cumulant", action="store_true",
                    help="cumulant-driven TGK2: derive θ,τ,c₂,s₂ per layer from running input stats.")
    ap.add_argument("--cum-c", type=float, default=1.5)
    ap.add_argument("--cum-A", type=float, default=0.4)
    ap.add_argument("--cum-B", type=float, default=0.1)
    ap.add_argument("--cum-gamma", type=float, default=0.05)
    ap.add_argument("--cum-warmup", type=int, default=100)
    ap.add_argument("--cum-momentum", type=float, default=0.99)
    ap.add_argument("--cum-only", type=str, default="",
                    help="comma list of cumulant params to derive (all others stay at defaults). "
                         "any of: theta,tau,c2,s2. empty = all four.")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda")

    run_id = f"{args.tag}_{args.activation}_lr{args.lr:.0e}_s{args.seed}"
    log_path = LOGS / f"{run_id}.jsonl"
    log_f = open(log_path, "w")

    def emit(record: dict) -> None:
        log_f.write(json.dumps(record) + "\n")
        log_f.flush()

    emit({"event": "start", "args": vars(args), "run_id": run_id, "ts": time.time()})

    train_loader, test_loader = make_loaders(args.batch_size, args.data_seed, dataset=args.dataset)
    num_classes = 100 if args.dataset == "cifar100" else 10
    cum_kwargs = None
    if args.cumulant:
        cum_kwargs = dict(
            cum_c=args.cum_c, cum_A=args.cum_A, cum_B=args.cum_B,
            cum_gamma=args.cum_gamma, cum_warmup=args.cum_warmup,
            cum_momentum=args.cum_momentum,
        )
        if args.cum_only:
            allowed = {s.strip() for s in args.cum_only.split(",") if s.strip()}
            cum_kwargs.update(
                cum_use_theta=("theta" in allowed),
                cum_use_tau=("tau" in allowed),
                cum_use_c2=("c2" in allowed),
                cum_use_s2=("s2" in allowed),
            )
    model = CIFARNet(
        activation=args.activation,
        num_classes=num_classes,
        tau_init=args.tau_init,
        gsr=(args.gsr_lambda > 0),
        ema_theta=args.ema_theta,
        cumulant=args.cumulant,
        cum_kwargs=cum_kwargs,
    ).to(device)
    tgk2_modules = [m for m in model.modules() if m.__class__.__name__ == "TGK2"]

    if args.activation == "tgk2":
        with torch.no_grad():
            for m in tgk2_modules:
                if args.s1_init != 0.0:
                    m.s1.fill_(args.s1_init)
                if args.c1_init != 0.0:
                    m.c1.fill_(args.c1_init)
                if args.c2_init != 0.0:
                    m.c2.fill_(args.c2_init)
                if args.theta_init != 0.0:
                    m.theta.fill_(args.theta_init)
        def apply_schedule(spec, attr_name, transform=lambda x: x):
            if not spec:
                return
            sched = [float(x) for x in spec.split(",")]
            assert len(sched) == len(tgk2_modules), f"{attr_name} schedule length mismatch"
            with torch.no_grad():
                for m, v in zip(tgk2_modules, sched):
                    getattr(m, attr_name).fill_(transform(v))

        apply_schedule(args.tau_schedule, "log_tau", math.log)
        apply_schedule(args.theta_schedule, "theta")
        apply_schedule(args.s1_schedule, "s1")
        apply_schedule(args.c2_schedule, "c2")
        if args.freeze:
            frozen_names = {s.strip() for s in args.freeze.split(",") if s.strip()}
            for m in tgk2_modules:
                for name in frozen_names:
                    p = getattr(m, name, None)
                    if p is not None and isinstance(p, torch.nn.Parameter):
                        p.requires_grad = False

    if args.activation == "tgk2" and args.s2_schedule:
        sched = [float(x) for x in args.s2_schedule.split(",")]
        if len(sched) != len(tgk2_modules):
            raise ValueError(
                f"--s2-schedule has {len(sched)} entries but model has "
                f"{len(tgk2_modules)} TGK2 modules")
        with torch.no_grad():
            for m, s in zip(tgk2_modules, sched):
                m.s2.fill_(s)
    elif args.activation == "tgk2" and args.s2_init != 1.0:
        with torch.no_grad():
            for m in tgk2_modules:
                m.s2.fill_(args.s2_init)
    n_params = count_params(model)
    emit({"event": "model", "params": n_params})

    if args.activation == "tgk2" and args.act_lr_scale != 1.0:
        act_param_ids = set()
        for m in tgk2_modules:
            for p in m.parameters():
                if p.requires_grad:
                    act_param_ids.add(id(p))
        act_params = [p for p in model.parameters() if id(p) in act_param_ids]
        other_params = [p for p in model.parameters() if id(p) not in act_param_ids]
        optim = torch.optim.AdamW([
            {"params": other_params, "lr": args.lr},
            {"params": act_params, "lr": args.lr * args.act_lr_scale},
        ], weight_decay=args.weight_decay)
    else:
        optim = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    scheduler = None
    if args.scheduler == "onecycle":
        max_lrs = [g["lr"] for g in optim.param_groups]
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optim, max_lr=max_lrs, total_steps=total_steps,
            pct_start=0.3, anneal_strategy="cos",
            div_factor=25.0, final_div_factor=1e4,
        )

    diverged = False
    best_acc = 0.0
    final_acc = 0.0
    epochs_to_85 = None
    steps_to_85 = None
    step = 0
    t0 = time.time()

    for epoch in range(args.epochs):
        model.train()
        epoch_loss_sum = 0.0
        epoch_n = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
                if args.gsr_lambda > 0:
                    gsr_terms = []
                    for m in tgk2_modules:
                        if m.last_g is not None:
                            gsr_terms.append((m.last_g - 0.5).pow(2).mean())
                    if gsr_terms:
                        loss = loss + args.gsr_lambda * torch.stack(gsr_terms).mean()
            loss.backward()

            loss_val = float(loss.detach().item())
            if not math.isfinite(loss_val) or loss_val > args.diverge_threshold:
                diverged = True
                emit({
                    "event": "diverged", "step": step, "epoch": epoch,
                    "loss": loss_val,
                })
                break

            if step % 100 == 0:
                gn = grad_norm(model)
                emit({
                    "event": "step", "step": step, "epoch": epoch,
                    "loss": loss_val, "grad_norm": gn,
                })

            optim.step()
            if scheduler is not None:
                scheduler.step()
            epoch_loss_sum += loss_val * y.size(0)
            epoch_n += y.size(0)
            step += 1

        if diverged:
            break

        acc = evaluate(model, test_loader, device)
        epoch_loss = epoch_loss_sum / max(epoch_n, 1)
        elapsed = time.time() - t0
        emit({
            "event": "epoch", "epoch": epoch, "step": step,
            "train_loss": epoch_loss, "test_acc": acc, "elapsed": elapsed,
        })
        if acc > best_acc:
            best_acc = acc
        final_acc = acc
        if epochs_to_85 is None and acc >= 0.85:
            epochs_to_85 = epoch + 1
            steps_to_85 = step

    final_s2_per_layer = None
    if args.activation == "tgk2":
        final_s2_per_layer = [
            float(m.s2.detach().mean().item()) for m in tgk2_modules
        ]

    summary = {
        "run_id": run_id,
        "activation": args.activation,
        "lr": args.lr,
        "seed": args.seed,
        "epochs": args.epochs,
        "params": n_params,
        "diverged": diverged,
        "best_acc": best_acc,
        "final_acc": final_acc,
        "epochs_to_85": epochs_to_85,
        "steps_to_85": steps_to_85,
        "elapsed": time.time() - t0,
        "tag": args.tag,
        "s2_init": args.s2_init,
        "s2_schedule": args.s2_schedule,
        "final_s2_per_layer": final_s2_per_layer,
    }
    emit({"event": "summary", **summary})
    log_f.close()

    with open(SUMMARY, "a") as f:
        f.write(json.dumps(summary) + "\n")

    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
