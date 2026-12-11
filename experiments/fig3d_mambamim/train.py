"""MambaMIM training on REAL medical 3D data (MSD Task04_Hippocampus).
Compares SiLU vs TGK2 activations.

Loads .nii.gz files directly via nibabel (no monai transform pipeline).
"""
from __future__ import annotations

import sys
sys.modules["torch_xla"] = None

import argparse, json, time, glob, os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import nibabel as nib

THIS = Path(__file__).resolve().parent
SUBMISSION_ROOT = THIS.parent.parent

# Override these via env vars or CLI for reproducibility:
#   MAMBAMIM_REPO  → clone of https://github.com/FengheTan9/MambaMIM
#   MSD_HIPPO_DIR  → MSD Task04 Hippocampus data root (.nii.gz)
EXTERNAL_MIM = Path(os.environ.get("MAMBAMIM_REPO", THIS / "external" / "MambaMIM"))
DATA_DIR = Path(os.environ.get("MSD_HIPPO_DIR", THIS / "data" / "Task04_Hippocampus"))
sys.path.insert(0, str(EXTERNAL_MIM))
sys.path.insert(0, str(THIS))
sys.path.insert(0, str(SUBMISSION_ROOT))

from train_mamba_med import swap_mamba_activations, TGK2For3D
from tg import TGK2Conv as TGK2  # MambaMIM panel uses the conv-flavoured TGK2


def load_case(img_path, label_path, target_size=64):
    img = nib.load(img_path).get_fdata().astype(np.float32)
    lbl = nib.load(label_path).get_fdata().astype(np.int64)
    # Volume is roughly 35x50x35; we want to pad/crop to (target_size)^3.
    img_t = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)  # (1,1,D,H,W)
    lbl_t = torch.from_numpy(lbl).unsqueeze(0).unsqueeze(0).float()
    # Resize to target_size^3
    img_t = F.interpolate(img_t, size=(target_size,)*3, mode="trilinear", align_corners=False)
    lbl_t = F.interpolate(lbl_t, size=(target_size,)*3, mode="nearest")
    # Normalize image to ~unit variance
    img_t = (img_t - img_t.mean()) / (img_t.std() + 1e-3)
    return img_t.squeeze(0), lbl_t.squeeze(0).squeeze(0).long()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--activation", required=True, choices=["silu", "gelu", "tgk2"])
    ap.add_argument("--img-size", type=int, default=64)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--c2-uniform", type=float, default=0.0)
    ap.add_argument("--c2-schedule", type=str, default="",
                    help="comma-separated 24 c2 values (one per TGK2 module); overrides --c2-uniform")
    ap.add_argument("--act-lr-scale", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.9999)
    ap.add_argument("--gpu-mem-fraction", type=float, default=0.0)
    ap.add_argument("--ckpt-steps", type=str, default="500,1500,3000,5000")
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--augment", action="store_true",
                    help="random flip + 90° rotate + intensity jitter on each training sample")
    ap.add_argument("--lr-schedule", choices=["flat", "cosine"], default="flat")
    ap.add_argument("--lr-warmup", type=int, default=0,
                    help="linear warmup steps (only used with cosine)")
    ap.add_argument("--multi-class-dice", action="store_true",
                    help="report mean dice over foreground classes (not just binary fg vs bg)")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    if args.gpu_mem_fraction > 0:
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)

    # Load all training cases (260) — small dataset, fits in RAM
    img_files = sorted(glob.glob(str(DATA_DIR / "imagesTr" / "hippocampus_*.nii.gz")))
    lbl_files = sorted(glob.glob(str(DATA_DIR / "labelsTr" / "hippocampus_*.nii.gz")))
    print(f"loading {len(img_files)} cases at {args.img_size}^3...", flush=True)
    cases = []
    for ip, lp in zip(img_files, lbl_files):
        if "._" in os.path.basename(ip):  # skip macOS hidden
            continue
        try:
            cases.append(load_case(ip, lp, args.img_size))
        except Exception as e:
            print(f"  skipped {os.path.basename(ip)}: {e}")
    print(f"loaded {len(cases)} cases", flush=True)

    # Train/val split
    n_val = max(1, len(cases) // 5)
    train_cases = cases[:-n_val]
    val_cases = cases[-n_val:]
    print(f"train: {len(train_cases)}, val: {len(val_cases)}", flush=True)

    n_classes = 3  # background, hippocampus head, hippocampus body

    from models.network.hymamba import build_hybird
    model = build_hybird(in_channel=1, n_classes=n_classes, img_size=args.img_size)
    print(f"params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M", flush=True)

    sample_input = torch.randn(1, 1, args.img_size, args.img_size, args.img_size)
    n_swap = swap_mamba_activations(model, args.activation, sample_input=sample_input)
    n_tgk2 = sum(1 for m in model.modules() if isinstance(m, TGK2))
    print(f"swap: {n_swap}, TGK2 modules: {n_tgk2}", flush=True)

    tgk2_modules = [m for m in model.modules() if isinstance(m, TGK2)]
    if args.activation == "tgk2" and tgk2_modules:
        if args.c2_schedule:
            sched = [float(x) for x in args.c2_schedule.split(",")]
            assert len(sched) == len(tgk2_modules), \
                f"c2-schedule has {len(sched)} entries but model has {len(tgk2_modules)} TGK2 modules"
            with torch.no_grad():
                for m, v in zip(tgk2_modules, sched):
                    m.c2.fill_(v)
            print(f"applied c2_schedule (24 values, range [{min(sched)}, {max(sched)}])", flush=True)
        elif args.c2_uniform != 0.0:
            with torch.no_grad():
                for m in tgk2_modules:
                    m.c2.fill_(args.c2_uniform)
            print(f"applied c2_uniform={args.c2_uniform}", flush=True)

    device = torch.device("cuda")
    model = model.to(device)

    if args.activation == "tgk2" and args.act_lr_scale != 1.0 and tgk2_modules:
        act_ids = set()
        for m in tgk2_modules:
            for p in m.parameters():
                if p.requires_grad:
                    act_ids.add(id(p))
        act_params = [p for p in model.parameters() if id(p) in act_ids]
        other = [p for p in model.parameters() if id(p) not in act_ids]
        optim = torch.optim.AdamW([
            {"params": other, "lr": args.lr},
            {"params": act_params, "lr": args.lr * args.act_lr_scale},
        ], weight_decay=0.0)
        print(f"act_lr_scale={args.act_lr_scale}: act@{args.lr*args.act_lr_scale:.0e}, weights@{args.lr:.0e}", flush=True)
    else:
        optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)

    ema_decay = args.ema_decay
    ema_shadow = None
    if ema_decay > 0:
        ema_shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    out_dir = THIS / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_steps = [int(x) for x in args.ckpt_steps.split(",")]

    def augment(img, lbl):
        # img: (1, D, H, W) cpu tensor; lbl: (D, H, W) cpu tensor
        # Random flip on each spatial axis
        for dim_off, axis in enumerate([1, 2, 3]):  # img dims
            if rng.random() < 0.5:
                img = torch.flip(img, dims=[axis])
                lbl = torch.flip(lbl, dims=[axis - 1])
        # Random 90° rotation in one of the three planes
        plane = rng.choice(3)
        k = rng.choice(4)
        if k:
            if plane == 0:
                img = torch.rot90(img, k, dims=(2, 3))
                lbl = torch.rot90(lbl, k, dims=(1, 2))
            elif plane == 1:
                img = torch.rot90(img, k, dims=(1, 3))
                lbl = torch.rot90(lbl, k, dims=(0, 2))
            else:
                img = torch.rot90(img, k, dims=(1, 2))
                lbl = torch.rot90(lbl, k, dims=(0, 1))
        # Intensity jitter: gamma + scale
        gamma = float(np.exp(rng.uniform(-0.3, 0.3)))  # ≈ 0.74-1.35
        scale = 1.0 + rng.uniform(-0.1, 0.1)
        img = (img.sign() * (img.abs() + 1e-6).pow(gamma)) * scale
        return img.contiguous(), lbl.contiguous()

    @torch.no_grad()
    def eval_dice():
        model.eval()
        dices_bin = []
        per_class = [[] for _ in range(n_classes)]
        eval_loss = 0.0; nv = 0
        for img, lbl in val_cases:
            img = img.unsqueeze(0).to(device)
            lbl = lbl.unsqueeze(0).to(device)
            out = model(img)
            if isinstance(out, (list, tuple)): out = out[0]
            pred = out.argmax(dim=1)
            # Binary fg vs bg
            pb = (pred > 0).float(); gb = (lbl > 0).float()
            inter = (pb * gb).sum()
            dices_bin.append(((2 * inter + 1e-6) / (pb.sum() + gb.sum() + 1e-6)).item())
            # Per-class
            for c in range(n_classes):
                pc = (pred == c).float(); gc = (lbl == c).float()
                if gc.sum() == 0 and pc.sum() == 0:
                    continue
                inter_c = (pc * gc).sum()
                per_class[c].append(((2 * inter_c + 1e-6) / (pc.sum() + gc.sum() + 1e-6)).item())
            eval_loss += F.cross_entropy(out, lbl).item()
            nv += 1
        model.train()
        # Multi-class dice = mean over foreground classes (skip background class 0)
        fg_means = []
        for c in range(1, n_classes):
            if per_class[c]:
                fg_means.append(sum(per_class[c]) / len(per_class[c]))
        mc_dice = sum(fg_means) / len(fg_means) if fg_means else 0.0
        primary = mc_dice if args.multi_class_dice else (sum(dices_bin) / nv)
        return primary, eval_loss / nv, sum(dices_bin) / nv, mc_dice

    losses = []; eval_log = []; t0 = time.time()
    model.train()
    rng = np.random.RandomState(args.seed)
    base_lr = args.lr
    base_act_lr = args.lr * args.act_lr_scale
    import math as _math

    def lr_at(step):
        if args.lr_schedule == "flat":
            return 1.0
        # cosine with optional linear warmup
        if step < args.lr_warmup:
            return step / max(1, args.lr_warmup)
        progress = (step - args.lr_warmup) / max(1, args.steps - args.lr_warmup)
        return 0.5 * (1.0 + _math.cos(_math.pi * min(1.0, progress)))

    for step in range(1, args.steps + 1):
        # update LR multiplicatively
        m = lr_at(step)
        for pg, base in zip(optim.param_groups,
                            ([base_lr, base_act_lr] if len(optim.param_groups) == 2 else [base_lr])):
            pg["lr"] = base * m
        idx = rng.randint(len(train_cases))
        img, lbl = train_cases[idx]
        if args.augment:
            img, lbl = augment(img, lbl)
        img = img.unsqueeze(0).to(device, non_blocking=True)
        lbl = lbl.unsqueeze(0).to(device, non_blocking=True)
        optim.zero_grad(set_to_none=True)
        out = model(img)
        if isinstance(out, (list, tuple)): out = out[0]
        loss = F.cross_entropy(out, lbl)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        if ema_shadow is not None:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in ema_shadow:
                        ema_shadow[n].mul_(ema_decay).add_(p.detach(), alpha=1 - ema_decay)
        losses.append(float(loss.item()))
        if step % 50 == 0 or step == 1:
            recent = losses[-50:] if len(losses) >= 50 else losses
            print(f"step {step}: loss={loss.item():.4f}  avg50={sum(recent)/len(recent):.4f}  lr={optim.param_groups[0]['lr']:.2e}  elapsed {time.time()-t0:.0f}s", flush=True)
        if args.eval_every > 0 and step % args.eval_every == 0:
            primary, eloss, bin_dice, mc_dice = eval_dice()
            eval_log.append({"step": step, "dice": primary, "binary_dice": bin_dice,
                             "multiclass_dice": mc_dice, "eval_loss": eloss,
                             "elapsed": time.time()-t0})
            print(f"  EVAL @ step {step}: dice={primary:.4f}  bin={bin_dice:.4f}  mc={mc_dice:.4f}  eval_loss={eloss:.4f}", flush=True)
            with open(out_dir / f"{args.tag}_eval.json", "w") as f:
                json.dump(eval_log, f, indent=2)
        if step in ckpt_steps:
            ckpt_path = out_dir / f"{args.tag}_step{step}.pt"
            ckpt = {"state_dict": model.state_dict(), "args": vars(args), "step": step}
            if ema_shadow is not None:
                ckpt["ema_state_dict"] = {n: p.cpu() for n, p in ema_shadow.items()}
            torch.save(ckpt, ckpt_path)
            print(f"  saved ckpt at step {step}", flush=True)

    final_avg = sum(losses[-100:]) / min(100, len(losses))
    summary = {"activation": args.activation, "lr": args.lr, "seed": args.seed,
               "steps": args.steps, "final_avg100_loss": final_avg, "min_loss": min(losses),
               "elapsed": time.time() - t0, "tag": args.tag, "all_losses": losses}
    with open(out_dir / f"{args.tag}.json", "w") as f:
        json.dump(summary, f)
    print(json.dumps({k: v for k, v in summary.items() if k != "all_losses"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
