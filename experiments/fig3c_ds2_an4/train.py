"""DS2 from-scratch training on AN4: std (cuDNN) vs TGL (JIT PyTorch).

Both branches use the SAME architecture (CNN + 5 bi-LSTM layers + FC), trained
from random init. The only difference: the LSTM cell math.
- std uses cuDNN nn.LSTM
- TGL uses our jit-scripted TGLLSTMCell with bidirectional iteration

Speed: JIT TGL is ~3-5x slower than cuDNN. For H=128, expect:
  std  ~5-10 s/ep, TGL ~30-60 s/ep
"""

import argparse, json, os, sys, time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS = Path(__file__).resolve().parent
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
SUBMISSION_ROOT = THIS.parent.parent
sys.path.insert(0, str(THIS))
sys.path.insert(0, str(SUBMISSION_ROOT))

# DS2 upstream fork. Either:
#   1. Drop the upstream/ folder (https://github.com/SeanNaren/deepspeech.pytorch
#      pinned to the SHA used in the paper) under THIS / 'upstream', or
#   2. `pip install deepspeech-pytorch` and remove this sys.path.insert.
DS2_UPSTREAM = THIS / 'upstream'
if DS2_UPSTREAM.is_dir():
    sys.path.insert(0, str(DS2_UPSTREAM))

from deepspeech_pytorch.model import (
    DeepSpeech, BatchRNN, SequenceWise, MaskConv, InferenceBatchSoftmax,
    Lookahead,
)
from deepspeech_pytorch.loader.data_loader import SpectrogramDataset, AudioDataLoader
from deepspeech_pytorch.decoder import GreedyDecoder
from deepspeech_pytorch.validation import WordErrorRate, CharErrorRate
from deepspeech_pytorch.configs.train_config import SpectConfig

from tgl_batch_lstm import TGLBatchLSTM  # Triton fast path
from perconn_lstm import PerConnTGLLSTMCell
from tgl_lstm import TGLLSTMCell, TGLLSTMCellL4

# ── data ─────────────────────────────────────────────────────────────────
TRAIN_MFST = THIS / 'manifests/an4_train_manifest.json'
VAL_MFST = THIS / 'manifests/an4_val_manifest.json'
TEST_MFST = THIS / 'manifests/an4_test_manifest.json'
LABELS_FILE = THIS / 'upstream/labels.json'
LABELS = json.loads(LABELS_FILE.read_text()) if LABELS_FILE.exists() else None
# Per-run override so cells can run concurrently: the default single file is
# read-modify-written at the end of every run, so parallel cells would clobber
# each other's entries. The driver points each cell at its own file and merges.
RESULTS = Path(os.environ.get(
    'AN4_RESULTS_JSON', str(THIS / 'results' / 'results_scratch.json')))

SPECT_CFG = SpectConfig()  # defaults: 16k sample, 0.02 win, 0.01 stride


def make_loader(manifest, batch=8, num_workers=None):
    # Spectrograms are parsed synchronously with num_workers=0, which stalls the
    # GPU between steps (198 ms/batch vs 6.8 ms at 8 workers). SpectrogramParser
    # applies no augmentation -- only normalisation -- so worker count cannot
    # perturb the data; batches were verified bit-identical at 0 vs 8 workers.
    # Default is unchanged; override with AN4_NUM_WORKERS.
    if num_workers is None:
        num_workers = int(os.environ.get("AN4_NUM_WORKERS", "0"))
    ds = SpectrogramDataset(audio_conf=SPECT_CFG, input_path=str(manifest),
                            labels=LABELS, normalize=True)
    return AudioDataLoader(ds, batch_size=batch, num_workers=num_workers)


# ── model: same as upstream DS2 but smaller H, optionally TGL backend ───
def make_ds2(hidden_size=128, hidden_layers=5, kind='std', K=1, perconn=False, l4=False):
    # Compute rnn_input_size like upstream
    import math as _math
    rnn_in = int(_math.floor((SPECT_CFG.sample_rate * SPECT_CFG.window_size) / 2) + 1)
    rnn_in = int(_math.floor(rnn_in + 2 * 20 - 41) / 2 + 1)
    rnn_in = int(_math.floor(rnn_in + 2 * 10 - 21) / 2 + 1)
    rnn_in *= 32

    conv = MaskConv(nn.Sequential(
        nn.Conv2d(1, 32, kernel_size=(41, 11), stride=(2, 2), padding=(20, 5)),
        nn.BatchNorm2d(32),
        nn.Hardtanh(0, 20, inplace=True),
        nn.Conv2d(32, 32, kernel_size=(21, 11), stride=(2, 1), padding=(10, 5)),
        nn.BatchNorm2d(32),
        nn.Hardtanh(0, 20, inplace=True),
    ))

    rnns = []
    for i in range(hidden_layers):
        in_size = rnn_in if i == 0 else hidden_size
        bn = i > 0
        if kind == 'std':
            rnn = nn.LSTM(in_size, hidden_size, num_layers=1, bidirectional=True)
        else:
            # Random-init TGLBatchLSTM (not loaded from any nn.LSTM)
            if perconn:
                cell_cls = PerConnTGLLSTMCell
            elif l4:
                cell_cls = TGLLSTMCellL4
            else:
                cell_cls = TGLLSTMCell
            rnn = TGLBatchLSTM(in_size, hidden_size, bidirectional=True, K=K,
                               cell_cls=cell_cls)
        br = BatchRNN.__new__(BatchRNN)
        nn.Module.__init__(br)
        br.input_size = in_size; br.hidden_size = hidden_size; br.bidirectional = True
        br.batch_norm = SequenceWise(nn.BatchNorm1d(in_size)) if bn else None
        br.rnn = rnn
        br.num_directions = 2
        rnns.append(br)

    fc = nn.Sequential(SequenceWise(nn.Sequential(
        nn.BatchNorm1d(hidden_size),
        nn.Linear(hidden_size, len(LABELS), bias=False),
    )))

    # Build a minimal model module
    class DS2Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = conv
            self.rnns = nn.Sequential(*rnns)
            self.lookahead = None
            self.fc = fc
            self.inference_softmax = InferenceBatchSoftmax()
            self.labels = LABELS
        def get_seq_lens(self, input_length):
            seq_len = input_length
            for m in self.conv.modules():
                if type(m) == nn.Conv2d:
                    seq_len = ((seq_len + 2 * m.padding[1] - m.dilation[1] * (m.kernel_size[1] - 1) - 1) // m.stride[1] + 1)
            return seq_len.int()
        def forward(self, x, lengths):
            lengths = lengths.cpu().int()
            output_lengths = self.get_seq_lens(lengths)
            x, _ = self.conv(x, output_lengths)
            sizes = x.size()
            x = x.view(sizes[0], sizes[1] * sizes[2], sizes[3])
            x = x.transpose(1, 2).transpose(0, 1).contiguous()  # T,N,H
            for rnn in self.rnns:
                x, _ = rnn(x, output_lengths)
            x = self.fc(x)
            x = x.transpose(0, 1)
            return self.inference_softmax(x), output_lengths
    return DS2Tiny()


@torch.no_grad()
def evaluate(model, loader):
    model.eval().to(DEVICE)
    decoder = GreedyDecoder(model.labels)
    wer = WordErrorRate(decoder=decoder, target_decoder=decoder).to(DEVICE)
    cer = CharErrorRate(decoder=decoder, target_decoder=decoder).to(DEVICE)
    n = 0; t0 = time.time()
    for batch in loader:
        inputs, targets, input_pcts, tgt_sizes = batch
        input_sizes = input_pcts.mul_(int(inputs.size(3))).int()
        inputs = inputs.to(DEVICE)
        out, output_sizes = model(inputs, input_sizes)
        wer.update(preds=out, preds_sizes=output_sizes, targets=targets, target_sizes=tgt_sizes)
        cer.update(preds=out, preds_sizes=output_sizes, targets=targets, target_sizes=tgt_sizes)
        n += inputs.size(0)
    return {'wer': float(wer.compute()), 'cer': float(cer.compute()),
            'n_samples': n, 'eval_time_s': time.time() - t0}


def train(name, hidden_size=128, hidden_layers=5, kind='std', epochs=50,
          lr=3e-4, batch=8, tgl_lr_scale=1.0, K=1, perconn=False, l4=False, seed=42):
    torch.manual_seed(seed)
    import numpy as _np, random as _rd
    _np.random.seed(seed); _rd.seed(seed)
    model = make_ds2(hidden_size=hidden_size, hidden_layers=hidden_layers, kind=kind, K=K,
                     perconn=perconn, l4=l4).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{name}] kind={kind} H={hidden_size} L={hidden_layers}  params={n_params:,}")

    train_loader = make_loader(TRAIN_MFST, batch=batch)
    val_loader = make_loader(VAL_MFST, batch=batch)
    test_loader = make_loader(TEST_MFST, batch=batch)

    criterion = nn.CTCLoss(blank=LABELS.index('_'), reduction='sum', zero_infinity=True)
    # TGL params: theta_*, log_tau_*  (always)
    # Plus s_*, c_*  when L4 is enabled (per-unit (s,c) on each LSTM gate)
    # Match by leading prefix, e.g. "rnn.fwd.theta_i", "rnn.bwd.s_g", etc.
    def is_tgl(n):
        leaf = n.rsplit('.', 1)[-1]
        for prefix in ('theta_', 'log_tau_', 's_', 'c_'):
            if leaf.startswith(prefix):
                return True
        return False
    tgl_params, main_params = [], []
    for n, p in model.named_parameters():
        if is_tgl(n):
            tgl_params.append(p)
        else:
            main_params.append(p)
    groups = [{'params': main_params, 'lr': lr}]
    if tgl_params:
        tgl_lr = lr * tgl_lr_scale
        groups.append({'params': tgl_params, 'lr': tgl_lr, 'weight_decay': 0.0})
        print(f"[{name}] tgl_lr={tgl_lr:.1e} ({len(tgl_params)} params, wd=0)")
    opt = torch.optim.AdamW(groups, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.99)

    best = {'wer': float('inf')}
    history = []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        run = 0.0; n = 0
        for batch_data in train_loader:
            inputs, targets, input_pcts, tgt_sizes = batch_data
            input_sizes = input_pcts.mul_(int(inputs.size(3))).int()
            inputs = inputs.to(DEVICE); targets = targets.to(DEVICE)
            opt.zero_grad()
            out, out_sizes = model(inputs, input_sizes)
            log_probs = out.transpose(0, 1).log_softmax(-1)
            loss = criterion(log_probs, targets, out_sizes, tgt_sizes)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 400.0)
            opt.step()
            run += loss.item(); n += inputs.size(0)
        sched.step()
        val = evaluate(model, val_loader)
        history.append({'epoch': ep, 'train_loss': run/max(n,1),
                        'val_wer': val['wer'], 'val_cer': val['cer'],
                        'lr': sched.get_last_lr()[0]})
        if val['wer'] < best['wer']:
            best = val; best_state = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
        print(f"[{name}] ep {ep:3d}/{epochs}  loss {run/max(n,1):.2f}  "
              f"val WER {val['wer']:.2f}%  CER {val['cer']:.2f}%  best {best['wer']:.2f}%  "
              f"({time.time()-t0:.0f}s)")
    ckpt_dir = THIS / 'checkpoints_scratch'
    ckpt_dir.mkdir(exist_ok=True)
    if 'best_state' in dir():
        model.load_state_dict(best_state)
        ckpt_path = ckpt_dir / f'{name}.pt'
        torch.save({'state_dict': best_state, 'kind': kind,
                    'hidden_size': hidden_size, 'hidden_layers': hidden_layers,
                    'n_params': n_params, 'epochs': epochs,
                    'best_val': best}, ckpt_path)
        print(f"[{name}] saved checkpoint → {ckpt_path}")
    test = evaluate(model, test_loader)
    return {'kind': kind, 'hidden_size': hidden_size, 'hidden_layers': hidden_layers,
            'n_params': n_params, 'epochs': epochs, 'best_val': best,
            'test': test, 'history': history}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--kind', choices=['std', 'tgl'], default='std')
    p.add_argument('--H', type=int, default=128)
    p.add_argument('--L', type=int, default=5)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--tgl_lr_scale', type=float, default=1.0,
                   help='LR multiplier for TGL gating params (theta, log_tau)')
    p.add_argument('--K', type=int, default=1, help='Number of untied weight branches')
    p.add_argument('--perconn', action='store_true', help='Per-connection TGL gating')
    p.add_argument('--L4', action='store_true', help='Level 4: add (s, c) per gate')
    p.add_argument('--seed', type=int, default=42, help='Random seed (torch + numpy + python)')
    args = p.parse_args()
    suffix = f'_tglscale{args.tgl_lr_scale}' if args.tgl_lr_scale != 1.0 else ''
    suffix += f'_K{args.K}' if args.K > 1 else ''
    suffix += '_perconn' if args.perconn else ''
    suffix += '_L4' if args.L4 else ''
    if args.seed != 42:
        suffix += f'_s{args.seed}'
    name = f'scratch_{args.kind}_h{args.H}_L{args.L}{suffix}'
    out = train(name, hidden_size=args.H, hidden_layers=args.L, kind=args.kind,
                epochs=args.epochs, lr=args.lr, batch=args.batch,
                tgl_lr_scale=args.tgl_lr_scale, K=args.K, perconn=args.perconn,
                l4=args.L4, seed=args.seed)
    res = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    res[name] = out
    RESULTS.write_text(json.dumps(res, indent=2))
    print(f"\n[{name}] DONE  test WER {out['test']['wer']:.3f}%  CER {out['test']['cer']:.3f}%")


if __name__ == '__main__':
    main()
