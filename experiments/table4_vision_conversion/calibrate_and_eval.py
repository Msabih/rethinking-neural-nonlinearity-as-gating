#!/usr/bin/env python3
"""Table 4 (ViT-B/16 rows): per-layer calibration of the GELU conversion, K=2 and K=3.

Compares the baseline, the generic conversion (tau = 1.702) and the per-layer
calibrated conversion. Calibration fits each GELU layer's TG parameters on held-out
images (10 batches of 64 from the first 1,000 validation images); the test set starts
at image 1,000.

    python experiments/table4_vision_conversion/calibrate_and_eval.py --dataset imagenet --K 2 --test-samples 49000
    python experiments/table4_vision_conversion/calibrate_and_eval.py --dataset imagenet --K 3 --test-samples 5000
"""

import sys
from pathlib import Path
SUBMISSION_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(SUBMISSION_ROOT))

import json
import torch
from torch.utils.data import DataLoader
from pathlib import Path
import argparse

from baseline.model_configs import get_model
from baseline.dataset_loaders import get_dataset
from conversion.tglizer import TGLizer
from conversion.calibrator import TGLCalibrator


def test_calibration(model_name: str,
                     dataset_name: str,
                     num_calib_batches: int = 10,
                     num_test_samples: int = 5000,
                     K: int = 2):
    """
    Test calibration vs naive conversion.

    Returns dict with all results.
    """
    print("="*80)
    print(f"TGL CALIBRATION TEST: {model_name} on {dataset_name}")
    print("="*80)

    import os as _os
    device = _os.environ.get('TGL_DEVICE',
        'cuda' if torch.cuda.is_available() else 'cpu')

    # Load model
    print(f"\n[1] Loading model: {model_name}...")
    model, source = get_model(model_name, pretrained=True)
    model = model.to(device)
    model.eval()
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Load dataset
    print(f"\n[2] Loading dataset: {dataset_name}...")
    dataset, num_classes = get_dataset(dataset_name, split='val')

    # FIXED SPLIT: Use specific indices for reproducibility
    # Calibration: first 1000 images
    # Test: next 5000 images (or num_test_samples)
    calib_indices = list(range(0, 1000))
    test_indices = list(range(1000, min(1000 + num_test_samples, len(dataset))))

    calib_dataset = torch.utils.data.Subset(dataset, calib_indices)
    test_dataset = torch.utils.data.Subset(dataset, test_indices)

    calib_loader = DataLoader(calib_dataset, batch_size=64, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=0)

    print(f"  Calibration batches: {num_calib_batches}")
    print(f"  Test samples: {len(test_dataset)}")

    # Measure baseline
    print(f"\n[3] Measuring baseline accuracy...")
    baseline_acc = measure_accuracy(model, test_loader, device)
    print(f"  Baseline: {baseline_acc*100:.2f}%")

    # Convert to TGL (naive)
    print(f"\n[4] Converting to TGL (naive τ=1.702)...")
    tglizer = TGLizer(mode='auto', verbose=False)
    converted = tglizer.convert(model, verify=False)
    model_tgl_naive = converted.model

    naive_acc = measure_accuracy(model_tgl_naive, test_loader, device)
    print(f"  TGL (naive): {naive_acc*100:.2f}%")
    print(f"  Δ: {(naive_acc - baseline_acc)*100:+.2f}%")

    # Calibrate τ per layer
    print(f"\n[5] Calibrating K={K} per layer...")
    calibrator = TGLCalibrator(device=device)

    # Calibrate each GELU layer
    calib_results = calibrator.calibrate_all_layers(model, model_tgl_naive, calib_loader, K=K,
                                                    max_batches=num_calib_batches)

    # Apply calibration
    calibrator.apply_calibration(model_tgl_naive, calib_results)

    # Measure calibrated accuracy
    print(f"\n[6] Measuring calibrated accuracy...")
    calibrated_acc = measure_accuracy(model_tgl_naive, test_loader, device)
    print(f"  TGL (calibrated): {calibrated_acc*100:.2f}%")
    print(f"  Δ vs baseline: {(calibrated_acc - baseline_acc)*100:+.2f}%")
    print(f"  Δ vs naive: {(calibrated_acc - naive_acc)*100:+.2f}%")

    # Summary
    print("\n" + "="*80)
    print("RESULTS SUMMARY")
    print("="*80)
    print(f"Baseline:        {baseline_acc*100:.2f}%")
    print(f"TGL (naive):     {naive_acc*100:.2f}%  (Δ = {(naive_acc-baseline_acc)*100:+.2f}%)")
    print(f"TGL (calibrated): {calibrated_acc*100:.2f}%  (Δ = {(calibrated_acc-baseline_acc)*100:+.2f}%)")
    print(f"\nImprovement from calibration: {(calibrated_acc - naive_acc)*100:+.2f}%")
    print("="*80)

    results = {
        'model': model_name,
        'dataset': dataset_name,
        'K': K,
        'baseline_accuracy': baseline_acc,
        'naive_accuracy': naive_acc,
        'tgl_accuracy': calibrated_acc,
        'delta_naive': naive_acc - baseline_acc,
        'delta_calibrated': calibrated_acc - baseline_acc,
        'delta_accuracy': calibrated_acc - baseline_acc,
        'delta_accuracy_pct': (calibrated_acc - baseline_acc) * 100,
        'improvement': calibrated_acc - naive_acc,
        'num_activations_replaced': len(calib_results) if calib_results else 0,
        'status': 'PASS' if abs(calibrated_acc - baseline_acc) < 0.02 else 'FAIL',
    }

    # Save results to JSON
    results_dir = SUBMISSION_ROOT / 'repro_outputs' / 'table4' / 'calibration'
    results_dir.mkdir(parents=True, exist_ok=True)
    results_file = results_dir / f'{model_name}_{dataset_name}_K{K}_calibration.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {results_file}")

    return results


def measure_accuracy(model, dataloader, device):
    """Measure classification accuracy"""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = outputs.max(1)

            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    return correct / total


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='vit_base_patch16_224')
    parser.add_argument('--dataset', type=str, default='imagenet')
    parser.add_argument('--calib-batches', type=int, default=10)
    parser.add_argument('--test-samples', type=int, default=5000)
    parser.add_argument('--K', type=int, default=2, help='K=2 or K=3 for calibration')

    args = parser.parse_args()

    test_calibration(
        model_name=args.model,
        dataset_name=args.dataset,
        num_calib_batches=args.calib_batches,
        num_test_samples=args.test_samples,
        K=args.K
    )
