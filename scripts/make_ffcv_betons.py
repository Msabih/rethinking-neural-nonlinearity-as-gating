#!/usr/bin/env python3
"""Write FFCV .beton files for CIFAR-10 (optional fast data path of Fig. 3(a)).

    python scripts/make_ffcv_betons.py --dataset cifar10
    python experiments/fig3a_resmlp_width/train.py ... --ffcv

The files go to $FFCV_BETON_DIR (default ./data/ffcv), where train.py --ffcv reads
cifar10_train.beton and cifar10_test.beton. Requires `pip install ffcv`.
"""

import argparse
import os
from pathlib import Path
import torch
from torchvision import datasets
from ffcv.writer import DatasetWriter
from ffcv.fields import IntField, RGBImageField, BytesField

# Paths — override via DATA_ROOT / FFCV_ROOT env vars
DATA_ROOT = Path(os.environ.get('DATA_ROOT', './data'))
FFCV_ROOT = Path(os.environ.get('FFCV_BETON_DIR', './data/ffcv'))


def download_pytorch_dataset(dataset_name, train=True):
    """Download PyTorch dataset if not exists"""
    print(f"Checking {dataset_name} {'train' if train else 'test'}...")

    if dataset_name == 'cifar10':
        dataset = datasets.CIFAR10(
            root=str(DATA_ROOT),
            train=train,
            download=True
        )
    elif dataset_name == 'cifar100':
        dataset = datasets.CIFAR100(
            root=str(DATA_ROOT),
            train=train,
            download=True
        )
    elif dataset_name == 'mnist':
        dataset = datasets.MNIST(
            root=str(DATA_ROOT),
            train=train,
            download=True
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    return dataset


def create_beton_file(dataset_name, split='train', write_mode='smart'):
    """
    Convert PyTorch dataset to FFCV .beton format

    Args:
        dataset_name: 'cifar10', 'cifar100', or 'mnist'
        split: 'train' or 'test'
        write_mode: 'raw', 'smart', or 'jpg' (default: 'smart')
    """
    print("\n" + "="*70)
    print(f"Creating {dataset_name.upper()} {split.upper()} .beton file")
    print("="*70)

    # Download dataset
    is_train = (split == 'train')
    dataset = download_pytorch_dataset(dataset_name, is_train)

    # Create output directory
    output_dir = FFCV_ROOT  # flat layout, as read by fig3a_resmlp_width/train.py --ffcv
    output_dir.mkdir(parents=True, exist_ok=True)

    # Output path
    output_path = output_dir / f"{dataset_name}_{split}.beton"

    print(f"\nDataset: {len(dataset)} samples")
    print(f"Output: {output_path}")

    # Determine fields based on dataset
    if dataset_name == 'mnist':
        # MNIST is grayscale, convert to RGB or use BytesField
        # We'll convert grayscale to RGB for consistency
        fields = {
            'image': RGBImageField(write_mode=write_mode),
            'label': IntField()
        }
    else:
        # CIFAR datasets are RGB
        fields = {
            'image': RGBImageField(write_mode=write_mode),
            'label': IntField()
        }

    # Create writer
    writer = DatasetWriter(
        str(output_path),
        fields,
        num_workers=16
    )

    # Write dataset
    print("\nWriting .beton file...")
    writer.from_indexed_dataset(dataset)

    print(f"✓ Created: {output_path}")
    print(f"  Size: {output_path.stat().st_size / (1024**2):.2f} MB")

    return output_path


def create_all_beton_files(write_mode='smart'):
    """Create all .beton files for CIFAR-10, CIFAR-100, and MNIST"""

    datasets_to_create = [
        ('cifar10', 'train'),
        ('cifar10', 'test'),
        ('cifar100', 'train'),
        ('cifar100', 'test'),
        ('mnist', 'train'),
        ('mnist', 'test'),
    ]

    print("\n" + "="*70)
    print("Creating ALL .beton files")
    print("="*70)
    print(f"Datasets: CIFAR-10, CIFAR-100, MNIST")
    print(f"Write mode: {write_mode}")
    print(f"Output: {FFCV_ROOT}")
    print("")

    results = []

    for dataset_name, split in datasets_to_create:
        try:
            output_path = create_beton_file(dataset_name, split, write_mode)
            results.append((dataset_name, split, output_path, True))
        except Exception as e:
            print(f"✗ Failed: {dataset_name} {split}")
            print(f"  Error: {e}")
            results.append((dataset_name, split, None, False))

    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)

    success_count = sum(1 for _, _, _, success in results if success)

    for dataset_name, split, output_path, success in results:
        status = "✓" if success else "✗"
        print(f"{status} {dataset_name:10s} {split:5s}", end="")
        if success and output_path:
            size_mb = output_path.stat().st_size / (1024**2)
            print(f" - {size_mb:6.2f} MB")
        else:
            print(" - FAILED")

    print("")
    print(f"Success: {success_count}/{len(results)}")
    print("="*70)

    if success_count == len(results):
        print("\n🚀 All .beton files created successfully!")
        print("\nYou can now use FFCV dataloaders for blazingly fast training!")
    else:
        print("\n⚠️  Some files failed to create. Check errors above.")

    return results


def verify_beton_files():
    """Verify that .beton files can be loaded"""
    print("\n" + "="*70)
    print("VERIFYING .beton files")
    print("="*70)

    from ffcv.loader import Loader, OrderOption
    from ffcv.transforms import ToTensor, ToDevice
    from ffcv.fields.decoders import IntDecoder, SimpleRGBImageDecoder

    datasets = [
        'cifar10_train.beton',
        'cifar10_test.beton',
        'cifar100_train.beton',
        'cifar100_test.beton',
        'mnist_train.beton',
        'mnist_test.beton',
    ]

    for dataset_path in datasets:
        full_path = FFCV_ROOT / dataset_path

        if not full_path.exists():
            print(f"✗ Missing: {dataset_path}")
            continue

        try:
            # Create a simple loader
            loader = Loader(
                str(full_path),
                batch_size=64,
                num_workers=4,
                order=OrderOption.SEQUENTIAL,
                pipelines={
                    'image': [SimpleRGBImageDecoder(), ToTensor()],
                    'label': [IntDecoder(), ToTensor()],
                }
            )

            # Try loading one batch
            batch = next(iter(loader))
            images, labels = batch

            print(f"✓ {dataset_path:40s} | Shape: {images.shape} | Labels: {labels.shape}")

        except Exception as e:
            print(f"✗ Failed to load: {dataset_path}")
            print(f"  Error: {e}")

    print("="*70)


def main():
    parser = argparse.ArgumentParser(
        description='Create FFCV .beton files for CIFAR-10, CIFAR-100, MNIST'
    )

    parser.add_argument('--dataset', type=str, choices=['cifar10', 'cifar100', 'mnist'],
                       help='Dataset to convert')
    parser.add_argument('--split', type=str, choices=['train', 'test'],
                       help='Dataset split')
    parser.add_argument('--all', action='store_true',
                       help='Create all datasets (overrides --dataset)')
    parser.add_argument('--write-mode', type=str, default='smart',
                       choices=['raw', 'smart', 'jpg'],
                       help='FFCV write mode (default: smart)')
    parser.add_argument('--verify', action='store_true',
                       help='Verify .beton files after creation')

    args = parser.parse_args()

    if args.all:
        create_all_beton_files(args.write_mode)
    elif args.dataset and args.split:
        create_beton_file(args.dataset, args.split, args.write_mode)
    elif args.dataset:
        # Create both splits
        create_beton_file(args.dataset, 'train', args.write_mode)
        create_beton_file(args.dataset, 'test', args.write_mode)
    else:
        parser.print_help()
        return

    if args.verify:
        verify_beton_files()


if __name__ == '__main__':
    main()
