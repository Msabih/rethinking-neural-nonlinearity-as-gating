# Table 5: depth and width reduction on a second architecture and dataset

**Left, depth:** a plain VGG-style CNN with BatchNorm and no skip connections, uniform width 32,
on CIFAR-10. ReLU at depths 6–16 against TG_W K=2 (per-channel τ, θ) at depths 6–12. Without
residuals depth is expensive, and at width 32 the network is capacity-limited, so this tests
the depth claim of Fig. 3(b) where it is hardest. Recipe: Fig. 3(b), unchanged.

**Right, width:** the ResMLP width scan of Fig. 3(a) on SVHN, ReLU against TG_W K=2 at
h ∈ {0.5, 1, 2, 3}. Recipe: Fig. 3(a), with SVHN normalisation and without horizontal flips.

## Run

```bash
python reproduce.py table5                                     # both halves from the released runs
python experiments/table5_vgg_svhn/train_grid.py               # VGG-BN grid, 3 seeds, 4 runs in parallel
python scripts/aggregate_results.py table5 --runs experiments/table5_vgg_svhn/results
```

SVHN half, per seed and width (TG runs start from the same-seed ReLU checkpoint):

```bash
python experiments/fig3a_resmlp_width/train.py --dataset svhn --activation relu --hidden_factor 1 --seed 42 --ckpt_dir ckpts_svhn
python experiments/fig3a_resmlp_width/train.py --dataset svhn --activation tgl --K 2 --hidden_factor 1 --seed 42 \
    --transfer_from ckpts_svhn/resmlp_relu_K2_h1.0_best.pt
```

## Expected numbers

See the [README](../../README.md#results); per-run values with per-epoch histories are in
`data/results/table5_vgg_depth.json` and `data/results/table5_svhn_width.json`. About 1.5 hours
per ReLU run and 4.5 hours per TG_W run (VGG-BN) on one GPU. No checkpoints were kept for Table 5.

## Files

- `train_vgg.py`: one VGG-BN run; `train_grid.py`: the 3-seed grid (resumable)
- `data.py`: CIFAR-10 / SVHN loaders under the Fig. 3(a)/(b) recipes
- model: `models/vgg_tgl.py`
