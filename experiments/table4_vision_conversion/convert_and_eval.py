#!/usr/bin/env python3
"""Table 4 (vision rows): convert a pretrained network to TG and measure accuracy.

Loads a pretrained model, measures baseline top-1, replaces every activation with its
TG instance (conversion.TGLizer; no weights change) and measures top-1 again.
Exact activations (ReLU, SiLU, Sigmoid) give delta = 0; GELU uses the K=2
approximation (see calibrate_and_eval.py for per-layer calibration and K=3).

    python experiments/table4_vision_conversion/convert_and_eval.py --model resnet50 --dataset imagenet
    python experiments/table4_vision_conversion/convert_and_eval.py --model efficientnet_b0 --dataset imagenet
    python experiments/table4_vision_conversion/convert_and_eval.py --model vit_base_patch16_224 --dataset imagenet
ImageNet is read from $IMAGENET_DIR (see baseline/dataset_loaders.py).
"""

import sys
from pathlib import Path
SUBMISSION_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(SUBMISSION_ROOT))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import json
import time
from pathlib import Path
import argparse

from baseline.model_configs import get_model
from baseline.dataset_loaders import get_dataset
from conversion.tglizer import TGLizer


class ConversionTester:
    """Test TGL conversion accuracy on pretrained models"""

    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.results_dir = SUBMISSION_ROOT / 'repro_outputs' / 'table4' / 'conversion'
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def test_model_conversion(self,
                             model_name: str,
                             dataset_name: str,
                             num_samples: Optional[int] = None,
                             batch_size: int = 128,
                             error_threshold: float = 1e-3) -> Dict:
        """
        Baseline accuracy, TG conversion, TG accuracy.

        Returns dict with:
            - baseline_accuracy
            - tgl_accuracy
            - delta_accuracy
            - conversion_stats
            - verification (functional equivalence on dummy input)
        """
        print(f"\n{'='*80}")
        print(f"Table 4 conversion: {model_name} on {dataset_name}")
        print(f"{'='*80}\n")

        # ============================================================
        # Baseline: load model and measure accuracy
        # ============================================================

        print(f"[baseline] Loading model: {model_name}...")
        model, source = get_model(model_name, pretrained=True)
        model = model.to(self.device)
        model.eval()
        print(f"  Source: {source}")
        print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

        print(f"\n[baseline] Loading dataset: {dataset_name}...")
        dataset, num_classes = get_dataset(dataset_name, split='val')

        if num_samples is not None:
            dataset = torch.utils.data.Subset(dataset, range(min(num_samples, len(dataset))))
            print(f"  Using subset: {len(dataset)} samples")
        else:
            print(f"  Total samples: {len(dataset)}")

        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,  # Avoid Python 3.14 multiprocessing issues
            pin_memory=True
        )

        print(f"\n[baseline] Measuring baseline accuracy...")
        baseline_acc, baseline_time = self._measure_accuracy(model, dataloader)
        print(f"  Baseline Accuracy: {baseline_acc*100:.2f}%")
        print(f"  Inference Time: {baseline_time:.2f}s")

        # ============================================================
        # Convert to TG
        # ============================================================

        print(f"\n[TG] Converting to TGL...")
        tglizer = TGLizer(mode='auto', verbose=True)

        # Generate test input for functional verification
        test_input = next(iter(dataloader))[0][:4].to(self.device)  # Use 4 samples

        converted = tglizer.convert(
            model,
            test_input=test_input,
            verify=True,
            error_threshold=error_threshold
        )

        model_tgl = converted.model
        conversion_stats = converted.stats
        functional_verification = converted.verification

        # ============================================================
        # Measure TG accuracy
        # ============================================================

        print(f"\n[TG] Measuring TGL accuracy...")
        tgl_acc, tgl_time = self._measure_accuracy(model_tgl, dataloader)
        print(f"  TGL Accuracy: {tgl_acc*100:.2f}%")
        print(f"  Inference Time: {tgl_time:.2f}s")

        # ============================================================
        # Results
        # ============================================================

        delta_acc = tgl_acc - baseline_acc

        print(f"\n{'-'*80}")
        print(f"RESULTS:")
        print(f"  Baseline Accuracy: {baseline_acc*100:.2f}%")
        print(f"  TGL Accuracy:      {tgl_acc*100:.2f}%")
        print(f"  Δ Accuracy:        {delta_acc*100:+.4f}%")

        # Determine pass/fail based on category
        if conversion_stats:
            # Check if all activations are exact (hard mode, K≤3)
            all_exact = all(
                cfg['mode'] == 'hard' and cfg['K'] <= 3
                for cfg in conversion_stats.configs_used
            )

            if all_exact:
                # Category 1 or 2: Should be exact (Δ ≈ 0)
                passed = abs(delta_acc) < 0.005  # < 0.5%
                expected = "~0% (exact)"
            else:
                # Category 3: Soft mode, expect small error
                passed = abs(delta_acc) < 0.01  # < 1%
                expected = "<1% (soft mode)"

            status = "✅ PASS" if passed else "❌ FAIL"
            print(f"  Expected:          {expected}")
            print(f"  Status:            {status}")

        print(f"{'-'*80}\n")

        # Build result dict
        result = {
            'model': model_name,
            'dataset': dataset_name,
            'source': source,
            'baseline_accuracy': baseline_acc,
            'tgl_accuracy': tgl_acc,
            'delta_accuracy': delta_acc,
            'delta_accuracy_pct': delta_acc * 100,
            'num_samples': len(dataset),
            'baseline_time': baseline_time,
            'tgl_time': tgl_time,
            'conversion_stats': conversion_stats.__dict__ if conversion_stats else None,
            'functional_verification': functional_verification.__dict__ if functional_verification else None,
            'status': status if conversion_stats else 'UNKNOWN',
            'device': str(self.device),
        }

        # Save result
        output_file = self.results_dir / f"{model_name}_{dataset_name}_conversion.json"
        with open(output_file, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"Results saved to: {output_file}\n")

        return result

    def _measure_accuracy(self, model: nn.Module, dataloader: DataLoader) -> Tuple[float, float]:
        """Measure accuracy on dataset"""

        model.eval()
        correct = 0
        total = 0

        start_time = time.time()

        with torch.no_grad():
            for images, labels in dataloader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = model(images)

                # Handle output shape
                if len(outputs.shape) == 2:
                    # Standard classification: (batch, classes)
                    _, predicted = outputs.max(1)
                else:
                    # May need to handle other output shapes
                    predicted = outputs.argmax(dim=-1)

                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        elapsed = time.time() - start_time
        accuracy = correct / total

        return accuracy, elapsed


def run_all_tests(tester: ConversionTester):
    """Run the vision rows of Table 4."""

    imagenet_dataset = 'imagenet'
    num_samples = None  # Use full dataset

    tests = [
        # ReLU (exact)
        {'model': 'resnet50', 'dataset': imagenet_dataset},

        # Category 3: GELU (Soft)
        {'model': 'vit_base_patch16_224', 'dataset': imagenet_dataset},

        # Category 3: SiLU (Soft)
        {'model': 'efficientnet_b0', 'dataset': imagenet_dataset},

    ]

    results = []
    passed = 0
    failed = 0

    for test_config in tests:
        try:
            result = tester.test_model_conversion(**test_config, num_samples=num_samples)
            results.append(result)

            if result['status'] == '✅ PASS':
                passed += 1
            else:
                failed += 1

        except Exception as e:
            print(f"ERROR testing {test_config['model']}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Summary
    print("\n" + "="*80)
    print("CONVERSION TEST SUMMARY")
    print("="*80)
    print(f"Total: {len(results)} | Passed: {passed} | Failed: {failed}")
    print()

    for result in results:
        delta_pct = result['delta_accuracy_pct']
        print(f"{result['status']} {result['model']:30s} | "
              f"Baseline: {result['baseline_accuracy']*100:5.2f}% | "
              f"TGL: {result['tgl_accuracy']*100:5.2f}% | "
              f"Δ: {delta_pct:+.3f}%")

    print("="*80 + "\n")

    return results


def main():
    parser = argparse.ArgumentParser(description='Table 4: TG conversion of pretrained vision models')
    parser.add_argument('--model', type=str, help='Model name')
    parser.add_argument('--dataset', type=str, default='imagenet', help='Dataset name')
    parser.add_argument('--num-samples', type=int, help='Number of samples')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--all', action='store_true', help='ResNet-50, ViT-B/16 and EfficientNet-B0')
    parser.add_argument('--device', type=str,
                       default='cuda' if torch.cuda.is_available() else 'cpu')

    args = parser.parse_args()

    tester = ConversionTester(device=args.device)

    if args.all:
        run_all_tests(tester)
    elif args.model and args.dataset:
        tester.test_model_conversion(
            model_name=args.model,
            dataset_name=args.dataset,
            num_samples=args.num_samples,
            batch_size=args.batch_size
        )
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
