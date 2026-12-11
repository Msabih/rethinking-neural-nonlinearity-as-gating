# Fig. 3(c) and the Appendix D ablation: DeepSpeech2 on AN4

DeepSpeech2 (2-layer convolutional front-end, 5 bidirectional LSTM layers, CTC, greedy decoding)
on AN4 (853 train / 95 val / 130 test utterances). The standard LSTM is compared with **TG_A**:
per-unit trainable (τ, θ) on every gate, keeping each gate in its constant family
(s_k = 0, fixed c_k). The Appendix D ablation releases that constraint (`--L4`: per-gate s, c),
which moves the gates into the multiplicative family and degrades WER.

Recipe (Appendix D): AdamW, lr 3e-4, weight decay 1e-5 (TG parameters: weight decay 0 and the
learning-rate scale per H in `train_seeds.py`), ExponentialLR(γ = 0.99), batch 8, gradient clip 400,
50 epochs. TG-LSTM cells run as a fused Triton kernel on GPU and as a PyTorch loop on CPU.

## Setup

1. AN4 in the deepspeech.pytorch layout, `$AN4_DIR/{train,val,test}/an4/{wav,txt}/`. The
   prepared archive is the `an4.tar.gz` asset of the deepspeech.pytorch V3.0 release.
2. The upstream code, patched for Python ≥ 3.11:
   ```bash
   git clone https://github.com/SeanNaren/deepspeech.pytorch experiments/fig3c_ds2_an4/upstream
   git -C experiments/fig3c_ds2_an4/upstream apply ../ds2_py311_dataclass.patch
   ```
3. Manifests: `AN4_DIR=/path/to/an4 python experiments/fig3c_ds2_an4/make_manifests.py`

## Run

```bash
python reproduce.py fig3c                                  # plotted values from the released runs
python scripts/download_checkpoints.py fig3c fig3d_ds2     # 18 checkpoints, 600 MB
python experiments/fig3c_ds2_an4/eval_checkpoints.py       # test WER of every checkpoint
python experiments/fig3c_ds2_an4/train_seeds.py            # the multi-seed grid
python experiments/fig3c_ds2_an4/train.py --kind tgl --H 128 --seed 42              # one run
python experiments/fig3c_ds2_an4/train.py --kind tgl --H 192 --L4 --tgl_lr_scale 0.25   # ablation
```

## Expected numbers

The seed-42 checkpoints reproduce the published test WER exactly (CPU or GPU); the multi-seed
values are in [REPRODUCE.md](../../REPRODUCE.md#fig-3c-and-the-appendix-d-ablation-deepspeech2-on-an4)
and `data/results/fig3c_ds2_an4.json`. Training takes about 10 minutes (H=128) to an hour
(H=512) per run on one GPU.

## Files

- `train.py`: one run; appends to `results/results_scratch.json`, checkpoints to `checkpoints_scratch/`
- `train_seeds.py`: the Fig. 3(c) grid (serial, resumable)
- `eval_checkpoints.py`: evaluate checkpoints on AN4 test (and val with `--val`)
- `tgl_lstm.py`, `tgl_batch_lstm.py`, `perconn_lstm.py`: TG-LSTM cells and the bidirectional wrapper
- `make_manifests.py`, `ds2_py311_dataclass.patch`: data and upstream setup
