# Table 4 (vision rows): conversion of pretrained networks without fine-tuning

Every activation of a pretrained network is replaced by its TG instance (`conversion.TGLizer`);
no weight changes and no training. ReLU, SiLU and Sigmoid are exact K=2 instances, so ResNet-50
and EfficientNet-B0 keep their accuracy exactly. GELU is approximated at K=2 with the generic
τ = 1.702; fitting τ per layer on 640 calibration images narrows the gap, and K=3 closes it.

## Run

```bash
export IMAGENET_DIR=/path/to/imagenet          # with a val/ folder of class sub-folders
python scripts/run_table4.py                  # all vision rows plus the RNN rows, summarised
python experiments/table4_vision_conversion/convert_and_eval.py --model resnet50 --num-samples 50000
python experiments/table4_vision_conversion/calibrate_and_eval.py --K 2 --test-samples 49000
python experiments/table4_vision_conversion/calibrate_and_eval.py --K 3 --test-samples 5000
```

## Expected numbers

| Model | Baseline | TG | Δ | Recorded run |
|---|---|---|---|---|
| ResNet-50 | 80.35 | 80.35 | 0.00 | `data/results/table4/resnet50_imagenet_conversion.json` |
| EfficientNet-B0 | 77.67 | 77.67 | 0.00 | `…/efficientnet_b0_imagenet_conversion.json` |
| ViT-B/16, K=2 | 81.10 | 80.01 | −1.09 | `…/vit_base_patch16_224_imagenet_conversion.json` |
| ViT-B/16, K=2 calibrated | 80.86 | 80.46 | −0.40 | `…/vit_base_patch16_224_imagenet_K2_calibration.json` |
| ViT-B/16, K=3 (5K subset) | 85.14 | 85.14 | 0.00 | `…/vit_base_patch16_224_imagenet_K3_calibration.json` |

Models: ResNet-50 from torchvision (default weights), EfficientNet-B0 and ViT-B/16 from timm.
Calibration fits each GELU layer on a uniform sample of its pre-activations (`conversion/calibrator.py`).

## Files

- `convert_and_eval.py`: baseline accuracy, conversion, TG accuracy, functional check
- `calibrate_and_eval.py`: generic vs per-layer calibrated GELU conversion, K=2 or K=3
