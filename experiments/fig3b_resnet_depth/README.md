# Fig. 3(b): ResNet depth scan on CIFAR-10

Can K-branch convolutions compensate for fewer layers? CIFAR ResNets (3 stages, BasicBlock)
at depths 14, 20, 26 and 32 are trained from scratch with ReLU, with K=2 and K=3 TG_W
convolutions (module-level τ, θ) and with K=2 per-connection gating. Each TG convolution computes

$$a_j=\sum_i\sum_k g_k(x_i)\,w^{(k)}_{ji}\,x_i+b_j$$

as one grouped convolution. Recipe: SGD (momentum 0.9), lr 0.1, weight decay 1e-4, cosine
schedule, 200 epochs, batch 128, AMP, gradient clip 1.0; gate parameters at lr × 0.01 without
weight decay; RandomCrop + horizontal flip.

## Run

```bash
python reproduce.py fig3b
python scripts/eval_checkpoints.py fig3b
python scripts/train_fig3ab_grid.py --panels b --seeds 42 1337 2024
python experiments/fig3b_resnet_depth/train.py --seed 42 --phases relu k2     # a subset of arms
```

## Expected numbers

See [REPRODUCE.md](../../REPRODUCE.md#fig-3b-resnet-depth-scan-cifar-10); per-run values in
`data/results/fig3b_resnet_runs.json`; released checkpoints in `data/checkpoints/fig3b_resnet_cifar10/`.
About 30 minutes per cell on one GPU, K=3 about 2.7× longer.

## Files

- `train.py`: all depths and arms of one seed (`--phases relu k2 k3 perconn`; finished cells are skipped)
- models: `models/resnet.py`, `models/resnet_tgl.py`; TG convolution: `tg/conv2d.py`
