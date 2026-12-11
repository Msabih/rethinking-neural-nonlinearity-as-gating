<div align="center">

# Rethinking Neural Nonlinearity as Gating

**Muhammad Sabih · Frank Hannig · Jürgen Teich**<br>
Friedrich-Alexander-Universität Erlangen-Nürnberg (FAU)

**NeurIPS 2026**

[Paper (arXiv:2607.03148)](https://arxiv.org/abs/2607.03148) ·
[Checkpoints (Hugging Face)](https://huggingface.co/msabih/rethinking-neural-nonlinearity-as-gating) ·
[Reproduce the paper](REPRODUCE.md) ·
[Citation](#citation)

</div>

---

Activation functions are treated as an essential primitive of neural networks. We show
that the same nonlinearity is obtained by **input-conditioned threshold gating (TG)**:
each input element selects, through a sigmoid gate, among a few affine branches before
the multiply-accumulate. Standard activations, whether piecewise-linear (ReLU, PReLU,
Hardtanh) or smooth (SiLU, Sigmoid, Tanh, GELU), and softmax attention are instances of
this single primitive. This repository contains the TG library, the conversion tools for
pretrained networks, and the code, results and checkpoints behind every figure and table
of the paper.

## The primitive

A gate $g(x;\tau,\theta)=\sigma(\tau(x-\theta))$ softly compares an input with a threshold
$\theta$; the sharpness $\tau$ interpolates between a smooth gate and a hard step. With $K$
gates forming a partition of unity, the TG primitive replaces $\sigma(x_i)$ by

$$y_i=\sum_{k=1}^{K} g_k(x_i)\,\bigl(s_k\,x_i + c_k\bigr).$$

ReLU is $K{=}2$ with branches $(0, x)$ and a hard gate; SiLU is $K{=}2$ with $\tau=1$, exactly;
GELU is $K{=}2$ with $\tau=1.702$ (approximately) or $K{=}3$. Softmax is exact as well:
$\mathrm{softmax}(z)_i=\sigma\bigl(z_i-\mathrm{LSE}(z_{-i})\bigr)$, a gate on each logit with a
data-dependent threshold. Untying the branch weights gives the more expressive tiers used for
training from scratch: $\mathrm{TG}_A$ (activation only, ≤1% parameters), $\mathrm{TG}_W$
($K$ branch weight matrices) and $\mathrm{TG}_S$ (per-connection gates).

## Highlights

- **Lossless conversion, no retraining.** Every activation of a pretrained network maps to its
  TG instance with the weights untouched: ResNet-50, EfficientNet-B0, LSTM and GRU keep their
  accuracy exactly (Table 4), and SmolLM-135M and TinyLlama-1.1B keep their perplexity to
  floating-point precision with **all** FFN activations and attention softmaxes converted (Table 6).
- **More expressive per layer.** Trained from scratch, TG layers match wider or deeper ReLU
  networks. On CIFAR-10, a TG_W ResMLP at expansion h=1 matches ReLU at h=2–3 with comparable
  parameters, and a TG_W ResNet-20 (92.78%) reaches ReLU ResNet-32 (92.70%) (Fig. 3a, b). On
  VGG-BN without skip connections, TG_W at depth 10 beats ReLU at depth 16 (Table 5).
- **Fewer training steps.** TG_A reaches the baseline's converged quality 1.47–2.04× sooner
  on four model–dataset pairs: CNNs on CIFAR-10/100, DeepSpeech2 on AN4 and MambaMIM on
  3D medical segmentation (Fig. 3d).

<p align="center">
  <img src="assets/fig3.png" width="92%" alt="Fig. 3: complexity-expressiveness tradeoff in four panels">
</p>
<p align="center"><sub><b>Fig. 3.</b> (a) ResMLP width scan and (b) ResNet depth scan on CIFAR-10;
(c) DeepSpeech2 on AN4; (d) training-step speedup of TG_A. Mean ± std over 3 seeds (4 at H = 192 in (c)).
Rendered from the released results with <code>python scripts/make_figures.py</code>.</sub></p>

## Installation

```bash
git clone https://github.com/Msabih/rethinking-neural-nonlinearity-as-gating
cd rethinking-neural-nonlinearity-as-gating
pixi install                   # Linux, CUDA 12.x; or: pip install -r requirements.txt
python scripts/smoke_test.py   # CPU, a few seconds: imports, forward/backward, exact identities
```

The paper's results were produced with Python 3.11 and PyTorch 2.10. Triton is optional;
without it, or on CPU, every layer falls back to plain PyTorch.

## Quick start

Convert a pretrained network. No weights change, so the outputs are identical:

```python
import torch, torchvision
from conversion import TGLizer

model = torchvision.models.resnet50(weights="DEFAULT").eval()
tg_model = TGLizer(verbose=False).convert(model).model     # every ReLU -> its TG instance
x = torch.randn(1, 3, 224, 224)
print((model(x) - tg_model(x)).abs().max())                # 0
```

Run a Transformer with every attention softmax in TG form:

```python
import tg
with tg.patch_softmax():        # softmax(z)_i = sigmoid(z_i - LSE(z_-i)), Eq. (11)
    out = llm(input_ids)        # load Hugging Face models with attn_implementation="eager"
```

Use TG layers in a new model:

```python
from tg import KBranchLinear, TGK2

layer = KBranchLinear(256, 512, K=2)            # TG_W: K branch weights, gated per input element
act = TGK2(num_features=512, init_mode="gelu")  # TG_A: drop-in activation with trainable (s, c, tau, theta)
```

## Reproducing the paper

`reproduce.py` is the single entry point. By default it recomputes the paper's numbers from
the released per-run results (seconds, CPU); `--eval` re-evaluates released checkpoints or
pretrained models; `--train` runs the full protocol.

```bash
python reproduce.py            # list every item
python reproduce.py all        # every no-training check
python reproduce.py fig3       # Fig. 3 from the results, checked against the paper's figure
```

| Paper item | Default (from results) | `--eval` | `--train` |
|---|---|---|---|
| **Fig. 3(a)** ResMLP width, CIFAR-10 | `fig3a` | 14 checkpoints, CIFAR-10 test | `fig3a --train` |
| **Fig. 3(b)** ResNet depth, CIFAR-10 | `fig3b` | 12 checkpoints, CIFAR-10 test | `fig3b --train` |
| **Fig. 3(c)** DeepSpeech2, AN4 · App. D ablation | `fig3c` | 18 checkpoints, AN4 test | `fig3c --train` |
| **Fig. 3(d)** training-step speedup · App. D sensitivity | `fig3d` | — | `fig3d --train` |
| **Table 4** conversion of CNNs, ViT, RNNs | `table4` (RNN exactness) | ImageNet val | — |
| **Table 5** VGG-BN depth, ResMLP on SVHN | `table5` | — | `table5 --train` |
| **Tables 6, 7** conversion of LLMs | — | WikiText-2 + OpenWebText | — |

Every plotted value in Fig. 3 is verified against the results (`scripts/verify_reproduction.py`),
and the released checkpoints reproduce the recorded accuracies and word error rates.
[REPRODUCE.md](REPRODUCE.md) lists datasets, commands, expected numbers and runtimes per item.

## Results

**Table 4: conversion without fine-tuning.** ImageNet top-1 (%), MNIST for the RNNs.

| Model | Activations | K | Baseline | TG | Δ |
|---|---|---|---|---|---|
| ResNet-50 | ReLU | 2 | 80.35 | 80.35 | **0.00** |
| EfficientNet-B0 | SiLU + Sigmoid | 2 | 77.67 | 77.67 | **0.00** |
| ViT-B/16 | GELU | 2 | 81.10 | 80.01 | −1.09 |
| ViT-B/16 | GELU, calibrated | 2 | 80.86 | 80.46 | −0.40 |
| ViT-B/16 (5K subset) | GELU | 3 | 85.14 | 85.14 | **0.00** |
| LSTM (2 layers) | Sigmoid + Tanh | 2 | 98.09 | 98.09 | **0.00** |
| GRU (2 layers) | Sigmoid + Tanh | 2 | 98.89 | 98.89 | **0.00** |

**Table 6: end-to-end conversion of pretrained LLMs** (perplexity, sequence length 1024).

| Model | FFN | Attention | WikiText-2 softmax → TG | OpenWebText softmax → TG | Δ WT-2 |
|---|---|---|---|---|---|
| TinyLlama-1.1B | SiLU | softmax → sigmoid | 10.160 → 10.160 | 9.343 → 9.343 | 0.00% |
| SmolLM-135M | SiLU | softmax → sigmoid | 20.295 → 20.295 | 21.715 → 21.715 | 0.00% |
| GPT-2 124M | GELU | softmax → sigmoid | 29.249 → 29.314 | 21.037 → 21.215 | +0.22% |

**Table 5: depth and width reduction on a second architecture and dataset** (accuracy %, mean ± std over 3 seeds, parameters).

| VGG-BN depth (CIFAR-10) | ReLU | TG_W K=2 | | ResMLP width h (SVHN) | ReLU | TG_W K=2 |
|---|---|---|---|---|---|---|
| 6 | 87.19 ± 0.08 (48K) | 88.77 ± 0.32 (94K) | | 0.5 | 94.87 ± 0.24 (63K) | 95.62 ± 0.13 (100K) |
| 8 | 88.74 ± 0.10 (66K) | 89.97 ± 0.07 (131K) | | 1 | 95.45 ± 0.13 (100K) | 95.61 ± 0.13 (174K) |
| 10 | 89.66 ± 0.17 (85K) | 90.96 ± 0.16 (168K) | | 2 | 95.70 ± 0.06 (174K) | 95.61 ± 0.14 (322K) |
| 12 | 90.25 ± 0.14 (103K) | 91.40 ± 0.11 (205K) | | 3 | 95.51 ± 0.08 (248K) | 95.57 ± 0.09 (469K) |
| 14 | 90.46 ± 0.33 (122K) | — | | | | |
| 16 | 90.71 ± 0.18 (140K) | — | | | | |

## Checkpoints

Seed-42 checkpoints for Fig. 3(a, b) ship with the repository (`data/checkpoints/`, 48 MB).
The DeepSpeech2 and MambaMIM checkpoints of Fig. 3(c, d) and Appendix D (2.6 GB) are on the
[Hugging Face Hub](https://huggingface.co/msabih/rethinking-neural-nonlinearity-as-gating):

```bash
python scripts/download_checkpoints.py --list      # groups and sizes
python scripts/download_checkpoints.py fig3c       # SHA256-verified, into data/checkpoints/
```

Each multi-seed point of Fig. 3 averages three training runs; one checkpoint per setting is
released (all three seeds for the two Fig. 3(d) bars that have checkpoints). The per-run results
of every seed are in `data/results/`.

## Repository layout

```
tg/              TG primitive: gates, K-branch linear/conv layers, TG activations, softmax as TG
conversion/      TGLizer (activation -> TG conversion of pretrained models) and GELU calibration
models/          ResMLP, ResNet and VGG-BN, each with a TG variant
kernels/triton/  optional fused GPU kernels (TG linear/conv, TG-LSTM forward + backward)
experiments/     one folder per figure/table: training and evaluation scripts, README
scripts/         reproduce, aggregate, verify, plot, download checkpoints, smoke test
data/results/    per-run results behind every number in the paper
data/checkpoints/  released checkpoints (Fig. 3a, b in git; the rest downloaded)
figures/         TikZ source of Fig. 3
```

## Citation

```bibtex
@inproceedings{sabih2026rethinking,
  title     = {Rethinking Neural Nonlinearity as Gating},
  author    = {Sabih, Muhammad and Hannig, Frank and Teich, J{\"u}rgen},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  eprint    = {2607.03148},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2607.03148}
}
```

## License

The code is released under the [MIT License](LICENSE). Datasets and pretrained models used by
the experiments keep their own licenses.

## Acknowledgements

The speech experiments build on [deepspeech.pytorch](https://github.com/SeanNaren/deepspeech.pytorch),
the 3D segmentation experiments on [MambaMIM](https://github.com/FengheTan9/MambaMIM), and the
vision and language models come from [timm](https://github.com/huggingface/pytorch-image-models),
[torchvision](https://github.com/pytorch/vision) and [Hugging Face Transformers](https://github.com/huggingface/transformers).
Datasets: ImageNet, CIFAR-10/100, SVHN, MNIST, AN4, MSD (Task04 Hippocampus), WikiText-2 and
OpenWebText.
