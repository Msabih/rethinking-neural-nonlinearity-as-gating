# Fig. 3(d), CIFAR bars: training-step speedup on CIFAR-10 and CIFAR-100

A 3-block CNN (64 → 128 → 256 channels, about 2.2M parameters, 7 activations) is trained for 30
epochs with its standard activation (SiLU on CIFAR-10, GELU on CIFAR-100) and with **TG_A K=2**
(`tg.TGK2Conv`) initialised at the GELU shape with a depth-graded c₂ schedule
(0, 0, 0, −0.05, −0.1, −0.1, −0.1). AdamW, lr 1e-3, weight decay 1e-4, batch 256; TG parameters
learn 4× faster than the weights.

Speedup = epochs the baseline needs to reach its converged accuracy (mean of its last 6 epochs,
centred rolling-3 smoothing) divided by the epochs TG_A needs.

## Run

```bash
python reproduce.py fig3d                              # all four bars from the released curves
bash experiments/fig3d_cifar_speedup/run_seeds.sh      # 12 runs: {C10, C100} x {baseline, TG_A} x 3 seeds
python scripts/speedup_from_logs.py                    # speedups from the new logs (needs all four pairs)
```

## Expected numbers

CIFAR-10 2.04 ± 0.23×, CIFAR-100 1.98 ± 0.43× (3 seeds). About 50 minutes per run on a
TITAN RTX, faster on recent GPUs. The DS2 and MambaMIM bars: [fig3c_ds2_an4](../fig3c_ds2_an4/README.md),
[fig3d_mambamim](../fig3d_mambamim/README.md).

## Files

- `train.py`: one run, logs one JSON line per epoch to `logs/<run>.jsonl`
- `model.py`: the CNN; the TG activation is `tg.TGK2Conv`
- `run_seeds.sh`: the 12 runs with the recorded recipe
