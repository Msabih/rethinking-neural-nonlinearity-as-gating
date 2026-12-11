# Reproducing the paper

Every figure and table can be checked at three levels:

| Level | What runs | Needs |
|---|---|---|
| **Results** (default) | recompute the paper's numbers from the released per-run results | CPU, seconds |
| **Checkpoints** (`--eval`) | evaluate released checkpoints or pretrained models | the test set; CPU works, GPU is faster |
| **Training** (`--train`) | the full training protocol | GPU; hours to days |

```bash
python reproduce.py            # overview of all items and modes
python reproduce.py all        # every results-level check (about a minute on CPU)
```

All statistics are mean ± sample standard deviation (ddof = 1) over seeds. Fig. 3(a)–(c) and
Table 5 use seeds 42, 1337 and 2024; seed 42 is the original run, whose checkpoints are released.
Datasets are read from these locations (or passed with `--data-dir`):

| Dataset | Used by | Location |
|---|---|---|
| CIFAR-10 / CIFAR-100, SVHN, MNIST | Fig. 3(a, b, d), Table 5 | downloaded by torchvision into `data/` |
| ImageNet (val) | Table 4 | `$IMAGENET_DIR` with `val/` class folders |
| AN4 | Fig. 3(c, d) | `$AN4_DIR` (layout below) |
| MSD Task04 Hippocampus | Fig. 3(d) | `$MSD_HIPPO_DIR` |
| WikiText-2, OpenWebText | Tables 6, 7 | Hugging Face `datasets` |

---

## Fig. 3(a): ResMLP width scan, CIFAR-10

```bash
python reproduce.py fig3a              # summary from data/results/fig3a_resmlp_runs.json
python reproduce.py fig3a --eval       # 14 released checkpoints on the CIFAR-10 test set
python reproduce.py fig3a --train      # 21 cells x 3 seeds, 300 epochs each
```

ResMLP (patch 4, embedding 96, 4 layers) with ReLU or K-branch TG layers. TG runs use
half-transfer: weights start from the same-seed ReLU checkpoint, (τ, θ) from scratch.

| h | 0.5 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| ReLU | 81.88 ± 0.24 | 84.74 ± 0.27 | 86.15 ± 0.12 | 86.90 ± 0.34 | 87.28 ± 0.21 |
| TG_W K=2 | 85.71 ± 0.33 | 87.00 ± 0.16 | 87.61 ± 0.20 | 88.21 ± 0.23 | 88.23 ± 0.27 |
| TG_S K=2 | 86.05 ± 0.22 | 87.08 ± 0.14 | 87.80 ± 0.23 | 88.49 ± 0.18 | 88.43 ± 0.27 |

About 20 minutes per cell on one RTX-class GPU. Details: [experiments/fig3a_resmlp_width](experiments/fig3a_resmlp_width/README.md).

## Fig. 3(b): ResNet depth scan, CIFAR-10

```bash
python reproduce.py fig3b
python reproduce.py fig3b --eval       # 12 released checkpoints
python reproduce.py fig3b --train      # 16 cells x 3 seeds, 200 epochs each
```

| depth | 14 | 20 | 26 | 32 |
|---|---|---|---|---|
| ReLU | 90.73 ± 0.24 | 91.91 ± 0.20 | 92.37 ± 0.12 | 92.70 ± 0.21 |
| TG_W K=2 | 91.61 ± 0.10 | 92.78 ± 0.26 | 93.09 ± 0.10 | 93.45 ± 0.08 |
| TG_W K=3 | 91.71 ± 0.33 | 92.78 ± 0.13 | 93.26 ± 0.19 | 93.35 ± 0.07 |

About 30 minutes per cell (K=3 about 2.7× longer). Details: [experiments/fig3b_resnet_depth](experiments/fig3b_resnet_depth/README.md).

## Fig. 3(c) and the Appendix D ablation: DeepSpeech2 on AN4

```bash
python reproduce.py fig3c                                   # from data/results/fig3c_ds2_an4.json
python experiments/fig3c_ds2_an4/make_manifests.py          # once; needs $AN4_DIR and the upstream clone
python reproduce.py fig3c --eval                            # downloads and evaluates 18 checkpoints
python reproduce.py fig3c --train
```

Test WER (%), standard LSTM vs TG_A (per-gate τ, θ). H=192 averages four budget-matched seeds;
one run (TG_A, H=192, seed 1337) failed to generalise (test WER 60.3% despite a converged
training loss) and is excluded by a best-validation-WER > 35 rule.

| H | 128 | 192 (n=4) | 256 | 512 |
|---|---|---|---|---|
| LSTM | 18.11 ± 2.35 | 15.82 ± 1.75 | 16.34 ± 2.64 | 11.30 ± 1.05 |
| TG_A | 17.46 ± 2.29 | 14.97 ± 2.81 | 12.98 ± 0.88 | 12.07 ± 1.98 |

The released seed-42 checkpoints reproduce the Appendix D ablation exactly (test WER):

| | H=128 | H=192 | H=256 | H=512 |
|---|---|---|---|---|
| TG_A K=2, constant family (preserved) | 15.01 | 13.07 | 12.29 | 10.35 |
| TG_A K=2, multiplicative family (violated) | 16.82 | 15.52 | 13.58 | 12.42 |
| standard LSTM | 19.53 | 15.91 | 13.45 | 11.77 |

Runs on CPU (pure-PyTorch TG-LSTM) or GPU (Triton). Training: about 10 minutes (H=128) to an hour
(H=512) per run on one GPU. Details: [experiments/fig3c_ds2_an4](experiments/fig3c_ds2_an4/README.md).

## Fig. 3(d) and the App. D sensitivity: training-step speedup

```bash
python reproduce.py fig3d           # speedups and the 9-setting sensitivity grid from the training curves
python reproduce.py fig3d --train   # CIFAR bars; see the experiment READMEs for DS2 and MambaMIM
```

Speedup = steps the baseline needs to reach its converged level (mean of its last 6 evaluations;
centred rolling-3 smoothing) divided by the steps TG_A needs to reach the same level.

| Pair | Baseline | Speedup (3 seeds) | Sensitivity range (9 settings) |
|---|---|---|---|
| CNN, CIFAR-10 | SiLU | 2.04 ± 0.23× | 1.82–2.12× |
| CNN, CIFAR-100 | GELU | 1.98 ± 0.43× | 1.57–2.03× |
| DeepSpeech2, AN4 | LSTM | 1.52 ± 0.26× | 1.15–1.48× |
| MambaMIM, MSD Hippocampus | SiLU | 1.47 ± 0.10× | 1.28–1.50× |

The sensitivity grid uses a trailing smoothing window and takes the converged level from the
smoothed baseline curve. The DS2 bar uses the per-gate (s, c, τ, θ) variant of TG_A.
`scripts/speedup_from_logs.py` rebuilds the curves from fresh training logs. Details:
[CIFAR](experiments/fig3d_cifar_speedup/README.md), [MambaMIM](experiments/fig3d_mambamim/README.md).

## Table 4: conversion without fine-tuning

```bash
python reproduce.py table4                              # LSTM / GRU conversion exactness (CPU)
IMAGENET_DIR=/path/to/imagenet python reproduce.py table4 --eval
```

| Model | Baseline | TG | Δ |
|---|---|---|---|
| ResNet-50 (ReLU) | 80.35 | 80.35 | 0.00 |
| EfficientNet-B0 (SiLU + Sigmoid) | 77.67 | 77.67 | 0.00 |
| ViT-B/16 (GELU, K=2) | 81.10 | 80.01 | −1.09 |
| ViT-B/16 (GELU, K=2, per-layer calibrated) | 80.86 | 80.46 | −0.40 |
| ViT-B/16 (GELU, K=3, 5K subset) | 85.14 | 85.14 | 0.00 |

ImageNet top-1 on the 50K validation set; the calibrated row calibrates on 640 images and tests
on a disjoint 49K split. Recorded runs: `data/results/table4/`. Details:
[vision](experiments/table4_vision_conversion/README.md), [RNN](experiments/table4_rnn_conversion/README.md).

## Table 5: second architecture and dataset

```bash
python reproduce.py table5            # both halves from data/results/table5_*.json
python reproduce.py table5 --train    # VGG-BN grid (3 seeds); SVHN: see the experiment README
```

Expected values are listed in the [README](README.md#results). VGG-BN uses the Fig. 3(b) recipe
at width 32; the SVHN scan uses the Fig. 3(a) recipe without horizontal flips. About 1.5 hours
per ReLU run and 4.5 hours per TG_W run on one GPU. Details: [experiments/table5_vgg_svhn](experiments/table5_vgg_svhn/README.md).

## Tables 6 and 7: conversion of pretrained LLMs

```bash
python reproduce.py table6 --eval
python experiments/table6_llm_conversion/convert_and_eval.py --models smollm_135m --also_swap_act   # one model
```

Perplexity on the first 200K WikiText-2 test tokens and 32 × 1024 OpenWebText tokens
(sequence length 1024, fp32), for the softmax baseline, softmax replaced by
σ(z_i − LSE(z_−i)), FFN activations replaced, and both. Recorded run:
`data/results/table6_llm_conversion.json`. On a GPU each model takes minutes; on CPU,
SmolLM-135M and GPT-2 take about an hour and TinyLlama-1.1B about four. Details:
[experiments/table6_llm_conversion](experiments/table6_llm_conversion/README.md).

---

## Known deviations

- **Fig. 3(a) checkpoints.** Two released seed-42 ReLU checkpoints evaluate below their recorded
  accuracy: h=2 gives 86.11 (recorded 86.27) and h=4 gives 87.09 (recorded 87.41). All other
  Fig. 3(a)/(b) checkpoints match to within two test images. The TG checkpoint at h=0.5 is not
  released.
- **Table 5 rounding.** Recomputed from the per-seed values, the VGG ReLU std at depths 8 and 10
  is 0.11 and 0.16; the paper prints 0.10 and 0.17 (rounded from three-decimal intermediates).
- **CPU vs GPU.** Evaluations on CPU can differ from the recorded GPU values by one or two test
  images (CIFAR-10) or in the fourth significant digit of a perplexity.
