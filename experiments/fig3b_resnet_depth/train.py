#!/usr/bin/env python3
"""Fig. 3(b): ResNet depth scan with K-branch threshold-gated convolutions.

Can K-branch convolutions compensate for fewer layers? Tests CIFAR-10 ResNets at
depths 14, 20, 26, 32 with:
  - ReLU baseline (standard ResNet)
  - TGL K=2 module-level gating (2 branch weights per conv)
  - TGL K=3 module-level gating (3 branch weights per conv)

The hypothesis: TGL at d=26 can match ReLU at d=32 by having more
expressive per-layer computation (K weight matrices + learned gating)
instead of more layers.

TGL formulation (paper Eq. 4, multiplicative family):
    a_j = sum_i sum_k  g_k(x_i) * w_ji^(k) * x_i  + b_j

Efficient implementation via grouped convolution (single cuDNN call per layer).
"""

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

SUBMISSION_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(SUBMISSION_ROOT))

from models.resnet import ResNet, BasicBlock
from models.resnet_tgl import resnet_tgl, BLOCKS_MAP


CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2023, 0.1994, 0.2010)

RESULTS_DIR_DEFAULT = Path(__file__).resolve().parent / 'results'
RESULTS_DIR = RESULTS_DIR_DEFAULT
CKPT_DIR = RESULTS_DIR / 'checkpoints'


def get_loaders(batch_size, data_dir='./data'):
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    trainset = datasets.CIFAR10(data_dir, train=True, download=True, transform=train_transform)
    testset = datasets.CIFAR10(data_dir, train=False, download=True, transform=test_transform)
    train_loader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    test_loader = torch.utils.data.DataLoader(
        testset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    return train_loader, test_loader


def train_epoch(model, loader, optimizer, criterion, device, scaler=None):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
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
        total_loss += loss.item()
        correct += outputs.argmax(1).eq(targets).sum().item()
        total += targets.size(0)
    return total_loss / len(loader), 100. * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.amp.autocast('cuda'):
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            total_loss += loss.item()
            correct += outputs.argmax(1).eq(targets).sum().item()
            total += targets.size(0)
    return total_loss / len(loader), 100. * correct / total


def run_single(exp_name, model, approach, depth, args, K=1):
    device = torch.device(args.device)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    result_path = RESULTS_DIR / f'{exp_name}_seed{args.seed}.json'
    if result_path.exists() and not args.overwrite:
        with open(result_path) as f:
            prev = json.load(f)
        if prev.get('epochs', 0) >= args.epochs:
            print(f"  Skipping {exp_name} (complete: {prev['epochs']} epochs, best={prev['best_acc']:.2f}%). --overwrite to rerun.")
            return
        else:
            print(f"  {exp_name} incomplete ({prev['epochs']}/{args.epochs} epochs). Re-running.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if getattr(args, 'fast', False):
        torch.backends.cudnn.benchmark = True
        try: torch.set_float32_matmul_precision('high')
        except Exception: pass

    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters())

    print(f"  {exp_name}: {approach} d={depth} K={K} | {total_params:,} params")

    train_loader, test_loader = get_loaders(args.batch_size, args.data_dir)

    # Separate LR for gate params (theta, log_tau)
    gate_params = [p for n, p in model.named_parameters() if 'theta' in n or 'log_tau' in n]
    other_params = [p for n, p in model.named_parameters() if 'theta' not in n and 'log_tau' not in n]
    param_groups = [{'params': other_params, 'lr': args.lr}]
    if gate_params:
        param_groups.append({'params': gate_params, 'lr': args.lr * args.gate_lr_scale})

    # No weight decay on gate params — don't regularize theta/tau toward zero
    for pg in param_groups:
        pg.setdefault('weight_decay', args.wd)
    if gate_params:
        param_groups[-1]['weight_decay'] = 0.0
    optimizer = optim.SGD(param_groups, momentum=0.9)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cuda')
    compiled = torch.compile(model)

    best_acc = 0
    test_accs = []
    t0 = time.time()

    for epoch in range(args.epochs):
        train_loss, train_acc = train_epoch(compiled, train_loader, optimizer, criterion, device, scaler=scaler)
        test_loss, test_acc = evaluate(compiled, test_loader, criterion, device)
        scheduler.step()
        test_accs.append(test_acc)

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), CKPT_DIR / f'{exp_name}_best.pt')

        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"    Epoch {epoch+1:3d}/{args.epochs}: "
                  f"train={train_acc:.1f}% test={test_acc:.1f}% best={best_acc:.1f}%")

    elapsed = time.time() - t0

    results = {
        'experiment': exp_name, 'approach': approach, 'depth': depth, 'K': K,
        'total_params': total_params, 'best_acc': best_acc, 'test_accs': test_accs,
        'epochs': args.epochs, 'seed': args.seed, 'batch_size': args.batch_size,
        'lr': args.lr, 'gate_lr_scale': args.gate_lr_scale,
        'time_min': elapsed / 60,
    }
    with open(result_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"    Done: best={best_acc:.2f}% in {elapsed/60:.1f}min\n")


def main(args):
    # --depths selects which cells this process runs, so independent cells can be
    # launched concurrently instead of serially within a phase. Selection only --
    # it changes nothing about how any cell trains.
    depths = getattr(args, 'depths', None) or [14, 20, 26, 32]
    phases = getattr(args, 'phases', None) or ['relu', 'k2', 'k3', 'perconn']

    # ================================================================
    # Phase 1: ReLU baselines
    # ================================================================
    if 'relu' in phases:
        print("=" * 60)
        print("PHASE 1: ReLU Baselines")
        print("=" * 60)
        for depth in depths:
            model = ResNet(BasicBlock, BLOCKS_MAP[depth])
            run_single(f'relu_d{depth}', model, 'ReLU', depth, args)

    # ================================================================
    # Phase 2: TGL K=2 module-level gating
    # ================================================================
    if 'k2' in phases:
        print("=" * 60)
        print("PHASE 2: TGL K=2 (module gating, 2 branch weights)")
        print("=" * 60)
        for depth in depths:
            model = resnet_tgl(depth, K=2, tau_init=1.0, gating_mode='module')
            run_single(f'tgl_K2_d{depth}', model, 'TGL_K2', depth, args, K=2)

    # ================================================================
    # Phase 3: TGL K=3 module-level gating
    # ================================================================
    if 'k3' in phases:
        print("=" * 60)
        print("PHASE 3: TGL K=3 (module gating, 3 branch weights)")
        print("=" * 60)
        for depth in depths:
            model = resnet_tgl(depth, K=3, tau_init=1.0, gating_mode='module')
            run_single(f'tgl_K3_d{depth}', model, 'TGL_K3', depth, args, K=3)

    # ================================================================
    # Phase 4: TGL K=2 per-connection gating
    # ================================================================
    if 'perconn' in phases:
        print("=" * 60)
        print("PHASE 4: TGL K=2 (per-connection gating, 2 branch weights)")
        print("=" * 60)
        for depth in depths:
            model = resnet_tgl(depth, K=2, tau_init=1.0, gating_mode='per_channel')
            run_single(f'tgl_K2_perconn_d{depth}', model, 'TGL_K2_perconn', depth, args, K=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--wd', type=float, default=1e-4)
    parser.add_argument('--gate_lr_scale', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fast', action='store_true',
                        help='cudnn.benchmark + TF32 matmul; ~30-50%% faster on Ampere+')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--data_dir', type=str, default='./data')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--depths', nargs='+', type=int, default=None,
                        help='Subset of depths to run (default: 14 20 26 32). '
                             'Lets independent cells run as separate concurrent '
                             'processes; does not alter any cell.')
    parser.add_argument('--phases', nargs='+', default=None,
                        choices=['relu', 'k2', 'k3', 'perconn'],
                        help='Which phases to run (default: all four, i.e. the '
                             'shipped behaviour). Lets an expensive arm be deferred: '
                             'K=3 costs ~2.7x K=2 per cell, so running '
                             '`--phases relu k2` first gets the ReLU-vs-TGW-K=2 '
                             'comparison finished across all seeds before K=3 starts. Completed cells are '
                             'skipped on re-invocation, so phases can be staged '
                             'freely without redoing work.')
    parser.add_argument('--results_dir', type=str, default=None,
                        help='Override results directory')
    args = parser.parse_args()

    if args.results_dir:
        RESULTS_DIR = Path(args.results_dir)
        CKPT_DIR = RESULTS_DIR / 'checkpoints'
        # rebind module-level globals (write through __main__.<name>):
        import sys as _sys
        _mod = _sys.modules[__name__]
        _mod.RESULTS_DIR = RESULTS_DIR
        _mod.CKPT_DIR = CKPT_DIR

    print("=" * 60)
    print("ResNet Depth Reduction — TGL K-branch vs ReLU on CIFAR-10")
    print(f"Depths: 14, 20, 26, 32 | K: 1(ReLU), 3 | Epochs: {args.epochs}")
    print("TGL formulation: a_j = sum_i sum_k g_k(x_i) * w_ji^(k) * x_i + b_j")
    print("=" * 60)

    main(args)
