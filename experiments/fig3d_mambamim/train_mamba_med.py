"""Fine-tune MambaMIM (~22M params) with TGK2 vs SiLU activation swap.

Loads pretrained MambaMIM (mambamim_mask75.pth, 87MB) and fine-tunes briefly
on a small medical-style 3D segmentation task. Compares SiLU baseline vs TGK2.

REQUIRES on host:
  - mamba-ssm with CUDA wheels matching your torch version
  - causal-conv1d
  - timm
  - mambamim_mask75.pth in checkpoints/  (download from MambaMIM Google Drive)
"""
from __future__ import annotations

import sys
sys.modules["torch_xla"] = None

import argparse, json, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import os

THIS = Path(__file__).resolve().parent

# MambaMIM upstream repo (https://github.com/FengheTan9/MambaMIM). Override via env.
EXTERNAL = Path(os.environ.get("MAMBAMIM_REPO", THIS / "external" / "MambaMIM"))
sys.path.insert(0, str(EXTERNAL))
sys.path.insert(0, str(THIS))

from tg import TGK2Conv as TGK2  # MambaMIM panel uses the conv-flavoured TGK2


class TGK2For3D(nn.Module):
    """Wrap TGK2 for channel-FIRST inputs: (B,C,D,H,W) or (B,C,T) or (B,C,H,W)."""

    def __init__(self, hidden_dim, **kwargs):
        super().__init__()
        self.tgk2 = TGK2(hidden_dim, **kwargs)

    def forward(self, x):
        if x.dim() == 5:
            B, C, D, H, W = x.shape
            return self.tgk2(x.reshape(B, C, D * H * W)).reshape(B, C, D, H, W)
        return self.tgk2(x)


class TGK2LastDim(nn.Module):
    """Wrap TGK2 for channel-LAST inputs: (..., C). Used inside MLP/transformer blocks."""

    def __init__(self, hidden_dim, **kwargs):
        super().__init__()
        self.tgk2 = TGK2(hidden_dim, **kwargs)

    def forward(self, x):
        orig_shape = x.shape
        flat = x.reshape(-1, orig_shape[-1])  # (N, C) — TGK2's 2D path uses dim 1 = C
        return self.tgk2(flat).reshape(orig_shape)


def _make_act(activation, hidden, channel_last=False):
    if activation == "tgk2":
        return TGK2LastDim(hidden) if channel_last else TGK2For3D(hidden)
    if activation == "silu":
        return nn.SiLU()
    if activation == "gelu":
        return nn.GELU()
    if activation == "relu":
        return nn.ReLU()
    if activation == "lrelu":
        return nn.LeakyReLU(0.01, inplace=True)
    return None


def swap_mamba_activations(model, activation: str, sample_input=None):
    """Walk MambaMIM and replace EVERY nn.SiLU/GELU/ReLU.

    Channel inference (in order):
      1. forward-hook capture (handles activations actually reachable in fwd)
      2. parent attrs (d_inner, dim, hidden_size, intermediate_size, channels, embed_dim, out_features)
      3. preceding Linear/Conv sibling's out_features/out_channels
    """
    n_swapped = 0
    captured = {}

    if sample_input is not None:
        handles = []
        def make_hook(n):
            def h(_m, inp):
                captured[n] = tuple(inp[0].shape)
            return h
        for name, mod in model.named_modules():
            if isinstance(mod, (nn.SiLU, nn.GELU, nn.ReLU, nn.LeakyReLU)):
                handles.append(mod.register_forward_pre_hook(make_hook(name)))
        model.eval()
        with torch.no_grad():
            try:
                _ = model(sample_input)
            except Exception:
                try:
                    if hasattr(model, "embeddings"):
                        _ = model.embeddings(sample_input)
                except Exception:
                    pass
        for h in handles:
            h.remove()

    def infer_from_parent(parent, channel_last):
        # MLP-style: act sits between fc1 and fc2; want fc1.out_features (wider hidden)
        if channel_last:
            for c in parent.children():
                of = getattr(c, "out_features", None)
                if isinstance(of, int) and of > 0:
                    return of
        for cand in ("d_inner", "dim", "hidden_size", "intermediate_size", "channels", "embed_dim", "out_features", "out_channels"):
            v = getattr(parent, cand, None)
            if isinstance(v, int) and v > 0:
                return v
        # Walk children — match any module exposing out_channels (Conv wrappers) or out_features (Linear wrappers)
        last = None
        for c in parent.children():
            oc = getattr(c, "out_channels", None)
            of = getattr(c, "out_features", None)
            if isinstance(oc, int) and oc > 0:
                last = oc
            elif isinstance(of, int) and of > 0:
                last = of
        return last

    def replace_child(parent, attr_or_idx, full_name):
        # Detect channel-last context. MlpChannel and Linear-only siblings = (..., C).
        ptype = type(parent).__name__
        has_conv = any(getattr(c, "out_channels", None) is not None for c in parent.children())
        has_linear = any(getattr(c, "out_features", None) is not None and getattr(c, "out_channels", None) is None
                         for c in parent.children())
        channel_last = (ptype in ("MlpChannel", "Mlp")) or (has_linear and not has_conv)
        # Resolve hidden size: hook-captured shape (pick last vs second dim) > parent inference
        shp = captured.get(full_name)
        hidden = None
        if shp is not None:
            hidden = shp[-1] if channel_last else (shp[1] if len(shp) >= 2 else shp[-1])
        if hidden is None:
            hidden = infer_from_parent(parent, channel_last)
        if hidden is None:
            return False
        new = _make_act(activation, hidden, channel_last=channel_last)
        if new is None:
            return False
        if isinstance(attr_or_idx, int):
            parent[attr_or_idx] = new
        else:
            setattr(parent, attr_or_idx, new)
        return True

    for parent_name, parent in list(model.named_modules()):
        # Direct named children (covers self.act, self.mamba.act, etc.)
        for attr, child in list(parent.named_children()):
            if isinstance(child, (nn.SiLU, nn.GELU, nn.ReLU, nn.LeakyReLU)):
                full = f"{parent_name}.{attr}" if parent_name else attr
                if replace_child(parent, attr, full):
                    n_swapped += 1
        # Indexed children of Sequential / ModuleList
        if isinstance(parent, (nn.Sequential, nn.ModuleList)):
            for i, child in enumerate(list(parent)):
                if isinstance(child, (nn.SiLU, nn.GELU, nn.ReLU, nn.LeakyReLU)):
                    full = f"{parent_name}.{i}" if parent_name else str(i)
                    if replace_child(parent, i, full):
                        n_swapped += 1
    return n_swapped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--activation", required=True, choices=["silu", "gelu", "tgk2"])
    ap.add_argument("--pretrained", type=str,
                    default=str(EXTERNAL / "checkpoints" / "mambamim_mask75.pth"))
    ap.add_argument("--n-classes", type=int, default=14)  # default in MambaMIM
    ap.add_argument("--img-size", type=int, default=96)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ema-decay", type=float, default=0.9999)
    ap.add_argument("--ckpt-steps", type=str, default="500,1000,2000")
    ap.add_argument("--eval-every", type=int, default=500,
                    help="run Dice eval on a held-out synthetic batch every N steps")
    ap.add_argument("--eval-batch", type=int, default=4)
    ap.add_argument("--gpu-mem-fraction", type=float, default=0.0,
                    help="cap GPU memory per process (e.g., 0.45 for ~9GB on 20GB GPU)")
    ap.add_argument("--data-mode", choices=["synthetic", "real"], default="synthetic",
                    help="synthetic: random 3D patches; real: requires nnUNet-format dataset")
    ap.add_argument("--data-path", type=str, default="")
    ap.add_argument("--c2-schedule", type=str, default="",
                    help="comma-separated c2 init values, one per TGK2 module")
    ap.add_argument("--c2-uniform", type=float, default=0.0,
                    help="apply uniform c2 init across all TGK2 modules (overrides --c2-schedule if both given)")
    ap.add_argument("--act-lr-scale", type=float, default=1.0,
                    help="LR multiplier for TGK2 activation params (vs conv weights)")
    ap.add_argument("--tag", type=str, required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    if args.gpu_mem_fraction > 0:
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
        print(f"GPU memory cap: {args.gpu_mem_fraction*100:.0f}% (~{args.gpu_mem_fraction*20:.1f}GB on 20GB)", flush=True)

    from models.network.hymamba import build_hybird
    model = build_hybird(in_channel=1, n_classes=args.n_classes, img_size=args.img_size)
    n = sum(p.numel() for p in model.parameters())
    print(f"MambaMIM params: {n/1e6:.1f}M", flush=True)

    # Load pretrained if available
    if Path(args.pretrained).exists():
        sd = torch.load(args.pretrained, map_location="cpu")
        msg = model.load_state_dict(sd, strict=False)
        print(f"loaded pretrained: missing={len(msg.missing_keys)} unexpected={len(msg.unexpected_keys)}", flush=True)
    else:
        print(f"NO pretrained at {args.pretrained} — training from scratch", flush=True)

    # Swap activations — use shape-detection forward pass for accurate channel sizing
    sample_input = torch.randn(1, 1, args.img_size, args.img_size, args.img_size)
    n_swapped = swap_mamba_activations(model, args.activation, sample_input=sample_input)
    n_tgk2 = sum(1 for m in model.modules() if isinstance(m, TGK2))
    print(f"swapped {n_swapped} activations → {args.activation}; TGK2 modules: {n_tgk2}", flush=True)

    # Apply c2 schedule / uniform
    tgk2_modules = [m for m in model.modules() if isinstance(m, TGK2)]
    if args.activation == "tgk2" and tgk2_modules:
        if args.c2_schedule:
            sched = [float(x) for x in args.c2_schedule.split(",")]
            assert len(sched) == len(tgk2_modules), f"c2 sched len {len(sched)} != n_tgk2 {len(tgk2_modules)}"
            with torch.no_grad():
                for m, v in zip(tgk2_modules, sched):
                    m.c2.fill_(v)
            print(f"applied c2 schedule: {sched}", flush=True)
        elif args.c2_uniform != 0.0:
            with torch.no_grad():
                for m in tgk2_modules:
                    m.c2.fill_(args.c2_uniform)
            print(f"applied uniform c2 = {args.c2_uniform} to {len(tgk2_modules)} modules", flush=True)

    device = torch.device("cuda")
    model = model.to(device)

    # Synthetic 3D segmentation: LEARNABLE task — target depends on input.
    # Each input is a smooth random Gaussian-blob field; target is the binary mask of
    # voxels above a learnable threshold (≈ "find the bright regions").
    # This makes the segmentation a deterministic function of input → model can learn.
    def gen_batch():
        B = args.batch_size
        S = args.img_size
        # Input: smooth 3D field via lowpass-filtered noise (so spatial structure exists)
        noise = torch.randn(B, 1, S, S, S, device=device)
        # Smooth via avg pool to add spatial coherence
        kernel_size = 5
        pad = kernel_size // 2
        smoothed = F.avg_pool3d(F.pad(noise, [pad]*6, mode='reflect'), kernel_size, 1)
        x = smoothed
        # Normalize to ~unit variance
        x = x / x.std(dim=[2,3,4], keepdim=True).clamp(min=1e-3)
        # Target: voxels above 0.5 sigma → class 1, else class 0
        target = (x.squeeze(1) > 0.5).long()
        return x, target

    # Param groups: separate LR for TGK2 activation params if act_lr_scale != 1
    if args.activation == "tgk2" and args.act_lr_scale != 1.0 and tgk2_modules:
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
        ], weight_decay=0.0)
        print(f"act_lr_scale={args.act_lr_scale}: {len(act_params)} act params at lr={args.lr*args.act_lr_scale:.0e}, "
              f"{len(other_params)} weight params at lr={args.lr:.0e}", flush=True)
    else:
        optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    ema_shadow = None
    if args.ema_decay > 0:
        ema_shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    out_dir = THIS / "results" / "finetune"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_steps = [int(x) for x in args.ckpt_steps.split(",")]

    # Held-out eval set: fixed input + matching target (same logic as gen_batch)
    g_eval = torch.Generator(device=device).manual_seed(12345)
    eval_noise = torch.randn(args.eval_batch, 1, args.img_size, args.img_size, args.img_size,
                             device=device, generator=g_eval)
    pad = 2
    eval_smoothed = F.avg_pool3d(F.pad(eval_noise, [pad]*6, mode='reflect'), 5, 1)
    eval_x = eval_smoothed / eval_smoothed.std(dim=[2,3,4], keepdim=True).clamp(min=1e-3)
    eval_target = (eval_x.squeeze(1) > 0.5).long()

    @torch.no_grad()
    def eval_dice():
        model.eval()
        out = model(eval_x)
        if isinstance(out, (list, tuple)): out = out[0]
        pred = out.argmax(dim=1)
        # Binary dice (foreground class 1 vs 0)
        pred_b = (pred > 0).float()
        gt_b = (eval_target > 0).float()
        inter = (pred_b * gt_b).sum()
        d = (2 * inter + 1e-6) / (pred_b.sum() + gt_b.sum() + 1e-6)
        eval_loss = F.cross_entropy(out, eval_target).item()
        model.train()
        return d.item(), eval_loss

    losses = []; eval_log = []; t0 = time.time()
    model.train()
    for step in range(1, args.steps + 1):
        x, target = gen_batch()
        optim.zero_grad(set_to_none=True)
        out = model(x)
        if isinstance(out, (list, tuple)):
            out = out[0]
        loss = F.cross_entropy(out, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        if ema_shadow is not None:
            with torch.no_grad():
                for nm, p in model.named_parameters():
                    if nm in ema_shadow:
                        ema_shadow[nm].mul_(args.ema_decay).add_(p.detach(), alpha=1 - args.ema_decay)
        losses.append(float(loss.item()))
        if step % 100 == 0 or step == 1:
            recent = losses[-50:] if len(losses) >= 50 else losses
            print(f"step {step}: loss={loss.item():.4f}  avg50={sum(recent)/len(recent):.4f}  elapsed {time.time()-t0:.0f}s", flush=True)
        # Periodic eval for early signal
        if args.eval_every > 0 and step % args.eval_every == 0:
            dice_v, eval_loss = eval_dice()
            eval_log.append({"step": step, "dice": dice_v, "eval_loss": eval_loss,
                             "elapsed": time.time() - t0})
            print(f"  EVAL @ step {step}: dice={dice_v:.4f}  eval_loss={eval_loss:.4f}", flush=True)
            # Persist eval log incrementally so we can read it during training
            with open(out_dir / f"{args.tag}_eval.json", "w") as f:
                json.dump(eval_log, f, indent=2)
        if step in ckpt_steps:
            ckpt_path = out_dir / f"{args.tag}_step{step}.pt"
            ckpt = {"state_dict": model.state_dict(), "args": vars(args), "step": step}
            if ema_shadow is not None:
                ckpt["ema_state_dict"] = {n: p.cpu() for n, p in ema_shadow.items()}
            torch.save(ckpt, ckpt_path)
            print(f"  saved checkpoint at step {step}: {ckpt_path}", flush=True)

    final_avg = sum(losses[-100:]) / min(100, len(losses))
    summary = {"activation": args.activation, "lr": args.lr, "seed": args.seed,
               "steps": args.steps, "n_params": n, "n_swapped": n_swapped,
               "final_avg100_loss": final_avg, "min_loss": min(losses),
               "elapsed": time.time() - t0, "tag": args.tag, "all_losses": losses}
    with open(out_dir / f"{args.tag}.json", "w") as f:
        json.dump(summary, f)
    print(json.dumps({k: v for k, v in summary.items() if k != "all_losses"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
