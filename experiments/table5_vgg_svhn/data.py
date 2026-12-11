#!/usr/bin/env python3
"""CIFAR-10 and SVHN dataloaders under the Fig. 3(a)/(b) recipes (used by Table 5).

  recipe='resmlp'  (Fig. 3(a)):  RandomCrop(32, pad 4) + [HFlip] + RandAugment(2, 9)
  recipe='resnet'  (Fig. 3(b)):  RandomCrop(32, pad 4) + [HFlip]

For SVHN only two things change, both inside the dataloader:
  1. normalisation constants (SVHN train-split statistics);
  2. no RandomHorizontalFlip: mirroring a house number destroys the label, so it is
     standard SVHN practice to omit it. Both arms of every comparison are treated alike.
Crop/padding, RandAugment(num_ops=2, magnitude=9), batch size, optimiser, schedule and
epoch budget are unchanged.
"""

import torch
from torchvision import datasets, transforms

# ── Normalization constants ────────────────────────────────────────────────
# CIFAR-10: the submission uses two std conventions, one per recipe. Both are
# reproduced verbatim so each panel's sibling matches its own parent figure.
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD_RESMLP = (0.2470, 0.2435, 0.2616)   # fig3a_resmlp_width/train.py
CIFAR10_STD_RESNET = (0.2023, 0.1994, 0.2010)   # fig3b_resnet_depth/train.py

# SVHN train-split (73,257 images) channel statistics.
SVHN_MEAN = (0.4377, 0.4438, 0.4728)
SVHN_STD = (0.1980, 0.2010, 0.1970)

NUM_CLASSES = {'cifar10': 10, 'svhn': 10}

# HFlip is a valid augmentation for CIFAR objects, not for digits.
HFLIP = {'cifar10': True, 'svhn': False}


def norm_stats(dataset: str, recipe: str):
    if dataset == 'cifar10':
        std = CIFAR10_STD_RESMLP if recipe == 'resmlp' else CIFAR10_STD_RESNET
        return CIFAR10_MEAN, std
    if dataset == 'svhn':
        return SVHN_MEAN, SVHN_STD
    raise ValueError(f"Unknown dataset: {dataset}")


def build_transforms(dataset: str, recipe: str):
    mean, std = norm_stats(dataset, recipe)

    train_ops = [transforms.RandomCrop(32, padding=4)]
    if HFLIP[dataset]:
        train_ops.append(transforms.RandomHorizontalFlip())
    if recipe == 'resmlp':
        train_ops.append(transforms.RandAugment(num_ops=2, magnitude=9))
    train_ops += [transforms.ToTensor(), transforms.Normalize(mean, std)]

    test_ops = [transforms.ToTensor(), transforms.Normalize(mean, std)]
    return transforms.Compose(train_ops), transforms.Compose(test_ops)


def _datasets(dataset: str, data_dir: str, train_tf, test_tf):
    if dataset == 'cifar10':
        train = datasets.CIFAR10(data_dir, train=True, download=True, transform=train_tf)
        test = datasets.CIFAR10(data_dir, train=False, download=True, transform=test_tf)
    elif dataset == 'svhn':
        # Standard train split only — the 531K 'extra' images are NOT used.
        root = f"{data_dir.rstrip('/')}/svhn"
        train = datasets.SVHN(root, split='train', download=True, transform=train_tf)
        test = datasets.SVHN(root, split='test', download=True, transform=test_tf)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    return train, test


def get_loaders(dataset: str = 'cifar10', recipe: str = 'resnet', batch_size: int = 128,
                data_dir: str = './data', num_workers: int = 4):
    """Return (train_loader, test_loader) for `dataset` under `recipe`'s pipeline."""
    train_tf, test_tf = build_transforms(dataset, recipe)
    trainset, testset = _datasets(dataset, data_dir, train_tf, test_tf)

    train_loader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
        persistent_workers=num_workers > 0)
    test_loader = torch.utils.data.DataLoader(
        testset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        persistent_workers=num_workers > 0)
    return train_loader, test_loader


def describe(dataset: str, recipe: str) -> str:
    mean, std = norm_stats(dataset, recipe)
    aug = ['RandomCrop(32, padding=4)']
    if HFLIP[dataset]:
        aug.append('RandomHorizontalFlip')
    if recipe == 'resmlp':
        aug.append('RandAugment(num_ops=2, magnitude=9)')
    return (f"dataset={dataset} recipe={recipe} | train aug: {' + '.join(aug)} | "
            f"mean={mean} std={std}")
