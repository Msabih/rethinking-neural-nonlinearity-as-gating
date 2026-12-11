# Fig. 3(d), MambaMIM bar: 3D segmentation on MSD Hippocampus

MambaMIM (Mamba + CNN U-Net hybrid, 41.8M parameters) segments the hippocampus (head and body)
in MSD Task04 volumes (208 train / 52 validation, 64³ crops). The baseline uses MambaMIM's
default SiLU; the recipe swaps all 24 activations for **TG_A K=2** (c₂ initialised at −0.05).
AdamW, lr 1e-4, batch 1, cosine schedule with 500 warm-up steps, EMA 0.9999, flip / rotation /
intensity augmentation, 30,000 steps; TG parameters learn 4× faster.

## Setup

1. MambaMIM, patched for timm ≥ 1.0:
   ```bash
   git clone https://github.com/FengheTan9/MambaMIM experiments/fig3d_mambamim/external/MambaMIM
   git -C experiments/fig3d_mambamim/external/MambaMIM apply "$PWD/external/mambamim_timm1x_imports.patch"
   ```
   (or clone elsewhere and set `MAMBAMIM_REPO`).
2. MSD Task04 Hippocampus from http://medicaldecathlon.com; set `MSD_HIPPO_DIR`.
3. CUDA build of `mamba-ssm` and `causal-conv1d`: `pixi install -e mamba`.

## Run

```bash
for s in 0 1 2; do for act in silu tgk2; do
  pixi run -e mamba python experiments/fig3d_mambamim/train.py --activation $act --steps 30000 \
      --act-lr-scale 4 --c2-uniform -0.05 --augment --lr-schedule cosine --lr-warmup 500 \
      --seed $s --tag mamba_${act}_s$s
done; done
python scripts/speedup_from_logs.py
python scripts/download_checkpoints.py fig3d_mamba     # final checkpoints of the six runs (2 GB)
```

`--c2-uniform` applies to the TG runs only; the SiLU runs ignore it.

## Expected numbers

Speedup 1.47 ± 0.10× over 3 seeds, measured on the multi-class Dice curve (validation every 500 steps).

## Files

- `train.py`: training and periodic evaluation; writes `results/<tag>_eval.json`
- `train_mamba_med.py`: the activation swap (`swap_mamba_activations`, `TGK2For3D`) and a
  fine-tuning variant from the pretrained MambaMIM checkpoint (not used in the paper)
