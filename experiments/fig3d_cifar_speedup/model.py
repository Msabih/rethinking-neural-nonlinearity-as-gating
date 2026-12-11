"""CNN + activation modules for the TGK2 LR-tolerance experiment.

Architecture: 3 conv blocks (64, 128, 256) → flatten → Linear(256) → Linear(10).
Activations compared: GELU (baseline) vs TGK2 (6-param two-branch gated).

TGK2:  y = (1 - g(x)) * (s1 * x + c1) + g(x) * (s2 * x + c2)
       g(x) = sigmoid(tau * (x - theta))
       Per-channel learnable (s1, c1, s2, c2, theta, log_tau).
       Init reproduces GELU: s1=0, c1=0, s2=1, c2=0, theta=0, tau=1.702.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


GELU_TAU = 1.702
# TGK2 is defined in tg/tgk2.py (single source of truth). The CIFARNet here
# uses the conv-flavoured TGK2Conv (per-channel, supports gsr/ema_theta/cumulant).
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from tg.tgk2 import TGK2Conv as TGK2  # noqa: E402


def make_activation(kind: str, num_features: int, tau_init: float = GELU_TAU,
                    gsr: bool = False, ema_theta: bool = False,
                    cumulant: bool = False, cum_kwargs: dict | None = None) -> nn.Module:
    if kind == "gelu":
        return nn.GELU()
    if kind == "tgk2":
        kw = dict(tau_init=tau_init, gsr=gsr, ema_theta=ema_theta, cumulant=cumulant)
        if cum_kwargs:
            kw.update(cum_kwargs)
        return TGK2(num_features, **kw)
    if kind == "relu":
        return nn.ReLU(inplace=True)
    if kind == "silu":
        return nn.SiLU(inplace=True)
    if kind == "tanh":
        return nn.Tanh()
    raise ValueError(f"unknown activation: {kind}")


class CIFARNet(nn.Module):
    def __init__(self, activation: str = "gelu", num_classes: int = 10,
                 tau_init: float = GELU_TAU,
                 gsr: bool = False, ema_theta: bool = False,
                 cumulant: bool = False, cum_kwargs: dict | None = None):
        super().__init__()
        self.activation = activation
        self.tau_init = tau_init
        ma = lambda c: make_activation(activation, c, tau_init=tau_init,
                                       gsr=gsr, ema_theta=ema_theta,
                                       cumulant=cumulant, cum_kwargs=cum_kwargs)

        c1, c2, c3 = 64, 128, 256
        self.conv1a = nn.Conv2d(3, c1, 3, padding=1)
        self.act1a = ma(c1)
        self.conv1b = nn.Conv2d(c1, c1, 3, padding=1)
        self.act1b = ma(c1)

        self.conv2a = nn.Conv2d(c1, c2, 3, padding=1)
        self.act2a = ma(c2)
        self.conv2b = nn.Conv2d(c2, c2, 3, padding=1)
        self.act2b = ma(c2)

        self.conv3a = nn.Conv2d(c2, c3, 3, padding=1)
        self.act3a = ma(c3)
        self.conv3b = nn.Conv2d(c3, c3, 3, padding=1)
        self.act3b = ma(c3)

        self.fc1 = nn.Linear(c3 * 4 * 4, 256)
        self.act_fc = ma(256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1a(self.conv1a(x))
        x = self.act1b(self.conv1b(x))
        x = F.max_pool2d(x, 2)

        x = self.act2a(self.conv2a(x))
        x = self.act2b(self.conv2b(x))
        x = F.max_pool2d(x, 2)

        x = self.act3a(self.conv3a(x))
        x = self.act3b(self.conv3b(x))
        x = F.max_pool2d(x, 2)

        x = x.flatten(1)
        x = self.act_fc(self.fc1(x))
        x = self.fc2(x)
        return x


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    for act in ("gelu", "tgk2", "relu"):
        m = CIFARNet(activation=act)
        x = torch.randn(2, 3, 32, 32)
        y = m(x)
        print(f"{act}: params={count_params(m):,}  out={tuple(y.shape)}")
