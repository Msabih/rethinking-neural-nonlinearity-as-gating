#!/usr/bin/env python3
"""
Dataset loaders for baseline testing.

Provides unified interface to load datasets with proper preprocessing.
"""

import torch
from torch.utils.data import Dataset
import torchvision
import torchvision.transforms as transforms
from typing import Tuple
import os
from PIL import Image


# ============================================================================
# TinyImageNet Dataset Class (Top-level for pickle compatibility)
# ============================================================================

class TinyImageNetVal(torch.utils.data.Dataset):
    """TinyImageNet validation set with custom annotation parsing"""

    def __init__(self, root, transform=None):
        self.root = root
        self.transform = transform
        self.images_dir = os.path.join(root, 'images')

        # Parse val_annotations.txt
        annotations_file = os.path.join(root, 'val_annotations.txt')
        self.samples = []
        self.class_to_idx = {}

        with open(annotations_file, 'r') as f:
            for line in f:
                parts = line.strip().split('\t')
                img_name = parts[0]
                class_name = parts[1]

                if class_name not in self.class_to_idx:
                    self.class_to_idx[class_name] = len(self.class_to_idx)

                self.samples.append((
                    os.path.join(self.images_dir, img_name),
                    self.class_to_idx[class_name]
                ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert('RGB')

        if self.transform:
            img = self.transform(img)

        return img, label


# ============================================================================
# Dataset Loading Functions
# ============================================================================

def get_dataset(dataset_name: str, split: str = 'val') -> Tuple[Dataset, int]:
    """
    Load dataset with proper preprocessing.

    Args:
        dataset_name: Dataset identifier
        split: 'train' or 'val'/'test'

    Returns:
        (dataset, num_classes)
    """

    if dataset_name == 'cifar10':
        return _load_cifar10(split), 10

    elif dataset_name == 'cifar100':
        return _load_cifar100(split), 100

    elif dataset_name == 'imagenet':
        return _load_imagenet(split), 1000

    elif dataset_name == 'mnist':
        return _load_mnist(split), 10

    elif dataset_name == 'tiny_imagenet' or dataset_name == 'tinyimagenet':
        return _load_tiny_imagenet(split), 200

    elif dataset_name == 'wikitext2':
        return _load_wikitext2(split), None  # Language modeling

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


def _load_cifar10(split: str) -> Dataset:
    """Load CIFAR-10"""

    # Standard CIFAR-10 preprocessing
    if split == 'train':
        transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465),
                               (0.2023, 0.1994, 0.2010)),
        ])
        train = True
    else:  # val/test
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465),
                               (0.2023, 0.1994, 0.2010)),
        ])
        train = False

    dataset = torchvision.datasets.CIFAR10(
        root='./data',
        train=train,
        download=True,
        transform=transform
    )

    return dataset


def _load_cifar100(split: str) -> Dataset:
    """Load CIFAR-100"""

    if split == 'train':
        transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408),
                               (0.2675, 0.2565, 0.2761)),
        ])
        train = True
    else:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408),
                               (0.2675, 0.2565, 0.2761)),
        ])
        train = False

    dataset = torchvision.datasets.CIFAR100(
        root='./data',
        train=train,
        download=True,
        transform=transform
    )

    return dataset


def _load_imagenet(split: str) -> Dataset:
    """
    Load ImageNet.

    Uses the directory pointed to by the IMAGENET_DIR env var.
    """

    # ImageNet standard preprocessing
    if split == 'train':
        transform = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225]),
        ])
        split_dir = 'train'
    else:
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225]),
        ])
        split_dir = 'val'

    # ImageNet root (with train/ and val/ class folders): set IMAGENET_DIR.
    imagenet_path = os.environ.get(
        'IMAGENET_DIR',
        '/path/to/imagenet',  # set IMAGENET_DIR env var
    )

    if not os.path.exists(imagenet_path):
        raise FileNotFoundError(
            f"ImageNet not found at {imagenet_path}\n\n"
            "  → Set IMAGENET_DIR=/path/to/imagenet  (expected structure:\n"
            f"      {imagenet_path}/train/ (1000 class dirs)\n"
            f"      {imagenet_path}/val/   (1000 class dirs, 50 images each))\n"
            "  → Or use --dataset tiny_imagenet  (200 classes, 64x64; download\n"
            "      from http://cs231n.stanford.edu/tiny-imagenet-200.zip and set\n"
            "      TINY_IMAGENET_DIR=/path/to/tiny-imagenet-200).\n"
            "  → Or use --dataset cifar10  (auto-downloads, only valid for ResNet-ELU)."
        )

    dataset = torchvision.datasets.ImageFolder(
        root=os.path.join(imagenet_path, split_dir),
        transform=transform
    )

    return dataset


def _load_mnist(split: str) -> Dataset:
    """Load MNIST"""

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train = (split == 'train')

    dataset = torchvision.datasets.MNIST(
        root='./data',
        train=train,
        download=True,
        transform=transform
    )

    return dataset


def _load_tiny_imagenet(split: str) -> Dataset:
    """
    Load TinyImageNet (200 classes, 64×64 images).

    For testing ImageNet-pretrained models, we resize to 224×224.
    Accuracy will be lower than normal, but Δ(orig vs TGL) is what matters.
    """

    tiny_imagenet_path = os.environ.get(
        'TINY_IMAGENET_DIR',
        '/path/to/tiny-imagenet-200',  # set TINY_IMAGENET_DIR env var
    )
    if not os.path.exists(tiny_imagenet_path):
        raise FileNotFoundError(
            f"Tiny-ImageNet not found at {tiny_imagenet_path}\n"
            "  → Set TINY_IMAGENET_DIR=/path/to/tiny-imagenet-200  (download from\n"
            "      http://cs231n.stanford.edu/tiny-imagenet-200.zip)\n"
        )

    # Resize 64×64 → 224×224 to match ImageNet-pretrained models
    if split == 'train':
        transform = transforms.Compose([
            transforms.Resize(256),  # Resize from 64×64
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225]),
        ])

        # Train uses standard ImageFolder structure
        dataset = torchvision.datasets.ImageFolder(
            root=os.path.join(tiny_imagenet_path, 'train'),
            transform=transform
        )

    else:  # val
        transform = transforms.Compose([
            transforms.Resize(256),  # Resize from 64×64
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225]),
        ])

        # Val has special structure: images/ dir + val_annotations.txt
        # Use top-level TinyImageNetVal class
        dataset = TinyImageNetVal(
            root=os.path.join(tiny_imagenet_path, 'val'),
            transform=transform
        )

    return dataset


def _load_wikitext2(split: str):
    """
    Load WikiText-2 for language modeling.

    NOTE: Requires torchtext
    """
    try:
        from torchtext.datasets import WikiText2
        from torchtext.data.utils import get_tokenizer
        from torchtext.vocab import build_vocab_from_iterator
    except ImportError:
        raise ImportError("torchtext not installed. Run: pip install torchtext")

    # For now, return placeholder
    # Full implementation would require tokenization, vocab building, etc.
    raise NotImplementedError("WikiText-2 loader not yet implemented for P1")


# Dataset metadata
DATASET_METADATA = {
    'cifar10': {
        'num_classes': 10,
        'train_samples': 50000,
        'val_samples': 10000,
        'image_size': 32,
        'auto_download': True,
    },
    'cifar100': {
        'num_classes': 100,
        'train_samples': 50000,
        'val_samples': 10000,
        'image_size': 32,
        'auto_download': True,
    },
    'imagenet': {
        'num_classes': 1000,
        'train_samples': 1281167,
        'val_samples': 50000,
        'image_size': 224,
        'auto_download': False,
    },
    'tiny_imagenet': {
        'num_classes': 200,
        'train_samples': 100000,
        'val_samples': 10000,
        'image_size': 64,  # Native size (resized to 224 for models)
        'auto_download': False,
        'note': '5× faster than full ImageNet, good for quick TGL testing',
    },
    'mnist': {
        'num_classes': 10,
        'train_samples': 60000,
        'val_samples': 10000,
        'image_size': 28,
        'auto_download': True,
    },
}


def get_dataset_metadata(dataset_name: str):
    """Get metadata for a dataset"""
    return DATASET_METADATA.get(dataset_name, {})
