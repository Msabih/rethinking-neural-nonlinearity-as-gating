# Fig. 3(a): ResMLP width scan on CIFAR-10

Does K-branch threshold gating let a narrower network match a wider ReLU network?
A ResMLP (patch 4, embedding 96, 4 layers) is trained at expansion factors
h ∈ {0.25, 0.5, 1, 2, 3, 4} with ReLU and with K=2 TG linear layers:

| Series | Gate parameters | Flags |
|---|---|---|
| TG_W, K=2 | (τ, θ) per layer | `--activation tgl --K 2` |
| TG_S, K=2 | (τ, θ) per connection | `--activation tgl --K 2 --per_connection` |
| per-weight, K=2 | (τ, θ) per weight, Triton kernel | `--activation tgl --K 2 --per_weight` |

TG runs use **half-transfer**: weights start from the same-seed ReLU checkpoint and (τ, θ)
are trained from scratch. Recipe: Adam, lr 1e-3, no weight decay, cosine schedule, batch 128,
300 epochs, RandomCrop + horizontal flip + RandAugment(2, 9), AMP, gradient clip 1.0.

## Run

```bash
python reproduce.py fig3a                        # plotted summary from the released runs
python scripts/eval_checkpoints.py fig3a         # released seed-42 checkpoints, CIFAR-10 test
python scripts/train_fig3ab_grid.py --panels a --seeds 42 1337 2024      # full grid
python scripts/aggregate_results.py fig3a --runs repro_outputs/fig3ab_grid/<timestamp>
```

One cell by hand:

```bash
python experiments/fig3a_resmlp_width/train.py --activation relu --hidden_factor 1 --seed 42 --ckpt_dir ckpts
python experiments/fig3a_resmlp_width/train.py --activation tgl --K 2 --hidden_factor 1 --seed 42 \
    --transfer_from ckpts/resmlp_relu_K2_h1.0_best.pt
```

`--dataset svhn` runs the same recipe on SVHN (Table 5, right); `--ffcv` uses FFCV loaders
(build them with `scripts/make_ffcv_betons.py`).

## Expected numbers

Mean ± std over seeds 42, 1337 and 2024 are in [REPRODUCE.md](../../REPRODUCE.md#fig-3a-resmlp-width-scan-cifar-10);
per-run values in `data/results/fig3a_resmlp_runs.json`; released checkpoints in
`data/checkpoints/fig3a_resmlp_cifar10/`. About 20 minutes per cell on one RTX-class GPU.

## Files

- `train.py`: one cell (model, data, half-transfer, training loop, checkpointing)
- models: `models/resmlp.py`, `models/resmlp_tgl.py`; TG layers: `tg/linear.py`, `tg/per_connection.py`
