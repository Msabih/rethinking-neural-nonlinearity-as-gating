#!/usr/bin/env python3
"""Fig. 3(a) and Table 5 (right): ResMLP width scan with TG_W / TG_S K-branch layers.

Trains one cell: a ResMLP with ReLU, or with K-branch threshold-gated linear layers
(TG_W: module-level gating; TG_S: per-connection; per-weight with the Triton kernel).
TG runs use half-transfer: weights start from the same-seed ReLU checkpoint and
(tau, theta) are trained from scratch.

    python experiments/fig3a_resmlp_width/train.py --activation relu --hidden_factor 1 --seed 42 \
        --ckpt_dir ckpts
    python experiments/fig3a_resmlp_width/train.py --activation tgl --K 2 --hidden_factor 1 --seed 42 \
        --transfer_from ckpts/resmlp_relu_K2_h1.0_best.pt [--per_connection | --per_weight]
    add --dataset svhn for Table 5 (right)

The full grid of Fig. 3(a) is driven by scripts/train_fig3ab_grid.py.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import datasets, transforms
from torchvision.transforms import v2 as transforms_v2
from tqdm import tqdm

# FFCV imports (optional)
try:
    from ffcv.loader import Loader, OrderOption
    from ffcv.transforms import ToTensor, ToDevice, ToTorchImage, RandomHorizontalFlip, RandomTranslate, Convert
    from ffcv.fields.decoders import IntDecoder, SimpleRGBImageDecoder
    from ffcv.transforms.common import Squeeze
    HAS_FFCV = True
except ImportError:
    HAS_FFCV = False

# Submission root is two levels up: experiments/<artifact>/<this file>
SUBMISSION_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(SUBMISSION_ROOT))

from models.resmlp import ResMLP  # Baseline
from models.resmlp_tgl import ResMLP_TGL  # K-branch TGL
from experiments.table5_vgg_svhn.data import get_loaders as get_svhn_loaders, describe as describe_data


def set_seed(seed, fast=False):
    """Set all random seeds.

    fast=False: deterministic, exactly reproducible (paper default).
    fast=True:  cudnn.benchmark + TF32 matmul. ~30-50% faster on Ampere+;
                seed-level reproducible only within ±0.05 pp.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if fast:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision('high')
        except Exception:
            pass
    else:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_cifar10_loaders(batch_size=128, data_dir='./data'):
    """CIFAR-10 loaders with RandAugment (Karimi's exact setup)"""

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2470, 0.2435, 0.2616)
        )
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2470, 0.2435, 0.2616)
        )
    ])

    trainset = datasets.CIFAR10(data_dir, train=True, download=True, transform=train_transform)
    testset = datasets.CIFAR10(data_dir, train=False, download=True, transform=test_transform)

    train_loader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, shuffle=True,
        num_workers=4, pin_memory=True, drop_last=True
    )
    test_loader = torch.utils.data.DataLoader(
        testset, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True
    )

    return train_loader, test_loader


def get_cifar10_ffcv_loaders(batch_size=128, device='cuda'):
    """
    FFCV data loaders for CIFAR-10 with same augmentations.

    RandAugment is applied on GPU via torchvision v2 transforms in the train loop
    (FFCV delivers uint8 tensors to GPU, RandAugment runs on those before normalization).
    """
    if not HAS_FFCV:
        raise ImportError("FFCV not installed. Install with: pip install ffcv")

    import os
    BETON_DIR = os.environ.get('FFCV_BETON_DIR', './data/ffcv')
    train_path = f'{BETON_DIR}/cifar10_train.beton'
    test_path = f'{BETON_DIR}/cifar10_test.beton'

    # CIFAR-10 normalization (same as torchvision loader)
    CIFAR_MEAN = np.array([0.4914, 0.4822, 0.4465]) * 255
    CIFAR_STD = np.array([0.2470, 0.2435, 0.2616]) * 255

    # Convert device to torch.device for FFCV
    if isinstance(device, str):
        device = torch.device(device)
    device_str = device

    # Train pipeline: decode + spatial augment, deliver as uint8 on GPU
    # (RandAugment applied in train loop on GPU uint8 before float conversion)
    train_image_pipeline = [
        SimpleRGBImageDecoder(),
        RandomTranslate(padding=4),  # Equivalent to RandomCrop(32, padding=4)
        RandomHorizontalFlip(),
        ToTensor(),
        ToTorchImage(),
        ToDevice(device, non_blocking=True),
    ]

    train_label_pipeline = [
        IntDecoder(),
        ToTensor(),
        Squeeze(),
        ToDevice(device, non_blocking=True),
    ]

    # Test pipeline
    test_image_pipeline = [
        SimpleRGBImageDecoder(),
        ToTensor(),
        ToTorchImage(),
        Convert(torch.float32),
        ToDevice(device, non_blocking=True),
    ]

    test_label_pipeline = [
        IntDecoder(),
        ToTensor(),
        Squeeze(),
        ToDevice(device, non_blocking=True),
    ]

    train_loader = Loader(
        train_path,
        batch_size=batch_size,
        num_workers=4,
        order=OrderOption.RANDOM,
        drop_last=True,
        pipelines={'image': train_image_pipeline, 'label': train_label_pipeline},
    )

    test_loader = Loader(
        test_path,
        batch_size=batch_size,
        num_workers=4,
        order=OrderOption.SEQUENTIAL,
        drop_last=False,
        pipelines={'image': test_image_pipeline, 'label': test_label_pipeline},
    )

    return train_loader, test_loader


CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
CIFAR_STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)

def train_epoch(model, train_loader, optimizer, criterion, device, ffcv=False,
                gpu_rand_augment=None, scaler=None):
    """Train for one epoch with mixed precision."""
    model.train()
    train_loss = 0
    correct = 0
    total = 0

    # For FFCV normalize on GPU
    mean = CIFAR_MEAN.to(device) if ffcv else None
    std = CIFAR_STD.to(device) if ffcv else None

    for inputs, targets in tqdm(train_loader, desc='Training', leave=False):
        inputs, targets = inputs.to(device), targets.to(device)
        if ffcv:
            if gpu_rand_augment is not None:
                inputs = gpu_rand_augment(inputs)
            inputs = (inputs.float() / 255.0 - mean) / std

        optimizer.zero_grad()
        with torch.amp.autocast('cuda'):
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        train_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    return train_loss / len(train_loader), 100. * correct / total


def test(model, test_loader, criterion, device, ffcv=False):
    """Evaluate with mixed precision."""
    model.eval()
    test_loss = 0
    correct = 0
    total = 0

    mean = CIFAR_MEAN.to(device) if ffcv else None
    std = CIFAR_STD.to(device) if ffcv else None

    with torch.no_grad(), torch.amp.autocast('cuda'):
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            if ffcv:
                inputs = (inputs / 255.0 - mean) / std

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    return test_loss / len(test_loader), 100. * correct / total


def main():
    parser = argparse.ArgumentParser(description='ResMLP + TGL Experiments (Correct Implementation)')

    # Model config
    parser.add_argument('--activation', type=str, default='tgl', choices=['relu', 'tgl'],
                       help='Activation: relu (baseline) or tgl (K-branch linear)')
    parser.add_argument('--K', type=int, default=2, help='TGL branches (2, 3, or 4)')
    parser.add_argument('--hidden_factor', type=float, default=4.0, help='MLP expansion')
    parser.add_argument('--embed_dim', type=int, default=96)
    parser.add_argument('--nlayers', type=int, default=4)
    parser.add_argument('--per_connection', action='store_true', help='Per-connection theta/tau')
    parser.add_argument('--per_weight', action='store_true', help='Per-weight theta/tau (KAN-like)')
    parser.add_argument('--theta_tau_lr_scale', type=float, default=1.0, help='LR scale for theta/tau (e.g., 0.01)')
    parser.add_argument('--transfer_from', type=str, default=None, help='Path to ReLU checkpoint to init weights')

    # Training config (Karimi's defaults)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--wd', type=float, default=0.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fast', action='store_true',
                        help='cudnn.benchmark + TF32 matmul; ~30-50%% faster on Ampere+')
    parser.add_argument('--data_dir', type=str, default='./data')
    parser.add_argument('--dataset', type=str, default='cifar10', choices=['cifar10', 'svhn'],
                        help='svhn = Table 5 (right). Recipe unchanged; only the loader '
                             '(split, normalization, no horizontal flip on digits) differs.')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--ffcv', action='store_true', help='Use FFCV for faster data loading')
    parser.add_argument('--results_dir', type=str, default=None,
                        help='Override results directory')
    parser.add_argument('--ckpt_dir', type=str, default=None,
                        help='Override checkpoint directory')

    args = parser.parse_args()

    print("=" * 70)
    print("ResMLP width scan: ReLU vs K-branch threshold gating")
    print("=" * 70)
    print(f"Activation: {args.activation.upper()}")
    if args.activation == 'tgl':
        print(f"TGL K: {args.K} (K separate weight matrices per linear layer)")
        mode = "per_weight" if args.per_weight else ("per_connection" if args.per_connection else "module")
        print(f"Gating mode: {mode}")
        print(f"θ,τ LR scale: {args.theta_tau_lr_scale}")
        if args.transfer_from:
            print(f"Transfer from: {args.transfer_from}")
    print(f"Hidden factor: {args.hidden_factor}x")
    print(f"Embed dim: {args.embed_dim}")
    print(f"Layers: {args.nlayers}")
    print(f"Epochs: {args.epochs}")
    print(f"Seed: {args.seed}")
    print("=" * 70)

    # Set seed
    set_seed(args.seed, fast=args.fast)

    # Device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")

    # Data loaders
    gpu_rand_augment = None
    if args.dataset != 'cifar10' and args.ffcv:
        raise ValueError("--ffcv is CIFAR-10 only; drop it for --dataset svhn")
    if args.ffcv:
        if not HAS_FFCV:
            print("WARNING: FFCV not available, falling back to PyTorch loaders")
            train_loader, test_loader = get_cifar10_loaders(args.batch_size, args.data_dir)
        else:
            print("Using FFCV data loaders (faster!)")
            train_loader, test_loader = get_cifar10_ffcv_loaders(args.batch_size, device)
            # GPU RandAugment via torchvision v2 (matches PyTorch loader augmentation)
            gpu_rand_augment = transforms_v2.RandAugment(num_ops=2, magnitude=9)
            print("Using GPU RandAugment (torchvision v2)")
    else:
        train_loader, test_loader = get_svhn_loaders(
            dataset=args.dataset, recipe='resmlp', batch_size=args.batch_size,
            data_dir=args.data_dir, num_workers=args.num_workers)
        print(describe_data(args.dataset, 'resmlp'))

    # Model
    if args.activation == 'relu':
        # Karimi's baseline
        model = ResMLP(
            in_channels=3,
            out_channels=10,
            img_size=32,
            patch_size=4,
            embed_dim=args.embed_dim,
            hidden_factor=args.hidden_factor,
            nlayers=args.nlayers
        ).to(device)
    else:
        # Our CORRECT TGL version with K weight matrices
        model = ResMLP_TGL(
            in_channels=3,
            out_channels=10,
            img_size=32,
            patch_size=4,
            embed_dim=args.embed_dim,
            hidden_factor=args.hidden_factor,
            nlayers=args.nlayers,
            K=args.K,
            trainable_theta=True,
            trainable_tau=True,
            tau_init=1.0,
            per_connection=args.per_connection,
            per_weight=args.per_weight,
        ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    # Show comparison to baseline at SAME hidden_factor
    baseline_at_same_h = 322410 * (args.hidden_factor / 4.0)  # Approximate
    print(f"  Ratio to ReLU @ same h={args.hidden_factor}: ~{total_params / max(baseline_at_same_h, 1):.2f}x")
    if args.activation == 'tgl':
        # TGL should be ~K× the params of ReLU at same hidden_factor
        print(f"  Expected: ~{args.K}x ReLU @ h={args.hidden_factor}")
    print()

    # Transfer learning from ReLU checkpoint
    if args.transfer_from and args.activation == 'tgl':
        print(f"Loading weights from {args.transfer_from}...")
        checkpoint = torch.load(args.transfer_from, map_location=device)
        relu_state = checkpoint if isinstance(checkpoint, dict) and 'state_dict' not in checkpoint else checkpoint.get('state_dict', checkpoint)

        # Map ReLU weights to TGL (copy to all K branches)
        tgl_state = model.state_dict()
        for name, param in relu_state.items():
            if name in tgl_state:
                tgl_state[name].copy_(param)
            # Map weights to K branches
            for k in range(args.K):
                tgl_name = name.replace('.layers.0.weight', f'.layers.0.weights.{k}')
                tgl_name = tgl_name.replace('.layers.2.weight', f'.layers.1.weights.{k}')
                if tgl_name in tgl_state and tgl_state[tgl_name].shape == param.shape:
                    tgl_state[tgl_name].copy_(param)
        model.load_state_dict(tgl_state, strict=False)
        print("Transfer complete!")

    # Optimizer with param groups — zero weight decay on gate params
    if args.activation == 'tgl':
        theta_tau_params = []
        other_params = []
        for name, p in model.named_parameters():
            if 'theta' in name or 'log_tau' in name:
                theta_tau_params.append(p)
            else:
                other_params.append(p)
        gate_lr = args.lr * args.theta_tau_lr_scale
        optimizer = optim.Adam([
            {'params': other_params, 'lr': args.lr, 'weight_decay': args.wd},
            {'params': theta_tau_params, 'lr': gate_lr, 'weight_decay': 0.0},
        ])
        print(f"Using separate LR: weights={args.lr}, θ/τ={gate_lr}")
    else:
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)

    # Scheduler
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Loss
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cuda')

    # torch.compile
    compiled = torch.compile(model)

    # Training loop
    best_acc = 0
    results = {
        'activation': args.activation,
        'dataset': args.dataset,
        'seed': args.seed,
        'epochs': args.epochs,
        'K': args.K if args.activation == 'tgl' else 1,
        'hidden_factor': args.hidden_factor,
        'embed_dim': args.embed_dim,
        'nlayers': args.nlayers,
        'total_params': total_params,
        'test_accs': [],
        'implementation': 'k_branch_linear',  # Mark as correct implementation
    }

    for epoch in range(args.epochs):
        train_loss, train_acc = train_epoch(compiled, train_loader, optimizer, criterion, device, ffcv=args.ffcv,
                                               gpu_rand_augment=gpu_rand_augment, scaler=scaler)
        test_loss, test_acc = test(compiled, test_loader, criterion, device, ffcv=args.ffcv)
        scheduler.step()

        results['test_accs'].append(test_acc)

        if test_acc > best_acc:
            best_acc = test_acc
            # Save best checkpoint
            ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else Path(__file__).resolve().parent / 'results' / 'checkpoints'
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            mode_tag = "_perweight" if args.per_weight else ("_perconn" if args.per_connection else "")
            ckpt_name = f"resmlp_{args.activation}_K{args.K}_h{args.hidden_factor}{mode_tag}_best.pt"
            torch.save(model.state_dict(), ckpt_dir / ckpt_name)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{args.epochs}: "
                  f"Train Loss={train_loss:.4f}, Train Acc={train_acc:.2f}%, "
                  f"Test Loss={test_loss:.4f}, Test Acc={test_acc:.2f}%, "
                  f"Best={best_acc:.2f}%")

    results['best_acc'] = best_acc
    results['final_acc'] = results['test_accs'][-1]

    # Save results
    mode_tag = "_perweight" if args.per_weight else ("_perconn" if args.per_connection else "")
    lr_tag = f"_lrscale{args.theta_tau_lr_scale}" if args.theta_tau_lr_scale != 1.0 else ""
    tf_tag = "_transfer" if args.transfer_from else ""
    exp_name = f"resmlp_{args.activation}_K{args.K}_h{args.hidden_factor}_d{args.embed_dim}_l{args.nlayers}{mode_tag}{lr_tag}{tf_tag}"
    save_dir = Path(args.results_dir) if args.results_dir else Path(__file__).resolve().parent / 'results'
    save_dir.mkdir(parents=True, exist_ok=True)

    with open(save_dir / f"{exp_name}_seed{args.seed}.json", 'w') as f:
        json.dump(results, f, indent=2)

    print()
    print("=" * 70)
    print("Training Complete!")
    print("=" * 70)
    print(f"Best test accuracy: {best_acc:.2f}%")
    print(f"Total parameters: {total_params:,}")
    print(f"Baseline (ReLU, ~322K): 87.30%")
    if args.activation == 'tgl':
        delta = best_acc - 87.30
        print(f"Delta vs baseline: {delta:+.2f}%")
        print(f"Params ratio: {total_params / 322410:.2f}x baseline")
    print(f"Results saved to: {save_dir / exp_name}_seed{args.seed}.json")


if __name__ == '__main__':
    main()
