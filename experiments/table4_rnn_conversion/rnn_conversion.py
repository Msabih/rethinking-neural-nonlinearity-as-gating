#!/usr/bin/env python3
"""Table 4 (RNN rows): exact conversion of LSTM / GRU gates to threshold gating.

Sigmoid and Tanh are exact K=2 TG instances (Table 2), so replacing every gate
nonlinearity of a recurrent network leaves its function unchanged. This script
builds 2-layer LSTM and GRU classifiers with explicit gate modules, converts them with
conversion.TGLizer and compares the outputs on the same inputs.

    python experiments/table4_rnn_conversion/rnn_conversion.py
    python experiments/table4_rnn_conversion/rnn_conversion.py --checkpoint lstm.pt --model lstm

By default the networks are randomly initialised (the identity does not depend on the
weights); pass --checkpoint to check a trained state dict of the same architecture.
Inputs are MNIST-shaped sequences: 28 time steps of 28 features.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from baseline.custom_rnn import ExplicitGRU, ExplicitLSTM, count_activations  # noqa: E402
from conversion.tglizer import TGLizer  # noqa: E402


class RNNClassifier(nn.Module):
    def __init__(self, kind: str, input_size=28, hidden_size=128, num_layers=2, num_classes=10):
        super().__init__()
        rnn = ExplicitLSTM if kind == "lstm" else ExplicitGRU
        self.rnn = rnn(input_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1])


@torch.no_grad()
def check(kind: str, checkpoint: Path | None, n: int, seed: int) -> bool:
    torch.manual_seed(seed)
    model = RNNClassifier(kind).eval()
    if checkpoint:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    x = torch.randn(n, 28, 28)
    acts = count_activations(model)
    converted = TGLizer(mode="auto", verbose=False).convert(model, verify=False).model.eval()
    a, b = model(x), converted(x)
    diff = (a - b).abs().max().item()
    agree = (a.argmax(1) == b.argmax(1)).float().mean().item() * 100
    left = count_activations(converted)
    ok = diff < 1e-5 and left.get("Sigmoid", 0) == 0 and left.get("Tanh", 0) == 0
    print(f"{kind.upper():4s} 2-layer: {acts.get('Sigmoid', 0)} Sigmoid + {acts.get('Tanh', 0)} Tanh replaced, "
          f"max |logit diff| = {diff:.1e}, prediction agreement = {agree:.1f}%  -> {'exact' if ok else 'NOT exact'}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["lstm", "gru", "both"], default="both")
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--n", type=int, default=256, help="number of input sequences")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    kinds = ["lstm", "gru"] if args.model == "both" else [args.model]
    ok = all([check(k, args.checkpoint, args.n, args.seed) for k in kinds])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
