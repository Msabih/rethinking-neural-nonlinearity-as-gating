"""Uniform plain VGG-style CNN with BatchNorm, no residual connections (Table 5, left).

Depth axis on a topology where depth is architecturally expensive: no skip
connections, so a depth-reduction claim cannot lean on residual shortcuts.

Why UNIFORM width rather than the standard VGG11/13/16 channel schedule: the
standard configs confound depth with width. Their param counts are not monotone
in a useful way (VGG11 -> 9.23M, VGG13 -> 9.41M: two extra conv layers add only
2% params, while VGG13 -> VGG16 adds 56%), so "depth d vs depth d' at comparable
parameters" becomes uninterpretable. Holding width constant makes parameters
essentially linear in depth, which is what the depth-reduction claim needs, and
it permits SINGLE-LAYER depth resolution.

Two arms, structurally matched:
  baseline : Conv2d -> BN -> ReLU
  TGW      : KBranchConv2d -> BN      (K-branch gating ABSORBS the activation,
                                       exactly as models/resnet_tgl.py does)

Architecture, depth D (= number of conv layers):
  conv0 : 3 -> C, then (D-1) x conv3x3 C -> C, BN after every conv
  4 MaxPool2d(2,2) placed at evenly spread conv indices -> 32 -> 16 -> 8 -> 4 -> 2
  global average pool -> Linear(C, num_classes)

Convention carried from ResNetTGL: the stem conv stays a plain Conv2d + ReLU
(K-branch gating on a 3-channel input buys nothing), so "every activation"
excludes the stem's. Documented, and inherited from the reference Fig. 3(b)
implementation rather than introduced here.
"""
from __future__ import annotations

import torch.nn as nn

from tg.conv2d import KBranchConv2d

WIDTH_DEFAULT = 128
N_POOLS = 4


def pool_positions(depth: int, n_pools: int = N_POOLS) -> set[int]:
    """1-indexed conv positions after which a MaxPool is inserted, evenly spread."""
    return {int(i * depth / n_pools + 0.5) for i in range(1, n_pools + 1)}


class UniformVGG(nn.Module):
    def __init__(self, depth: int, num_classes: int = 10, width: int = WIDTH_DEFAULT,
                 tgl: bool = False, K: int = 2, tau_init: float = 1.0,
                 gating_mode: str = 'per_channel'):
        super().__init__()
        if depth < N_POOLS:
            raise ValueError(f"depth {depth} must be >= {N_POOLS}")
        self.depth, self.width, self.tgl, self.K = depth, width, tgl, K
        pools = pool_positions(depth)
        layers = []
        in_ch = 3
        for i in range(1, depth + 1):
            if tgl and i > 1:
                layers += [KBranchConv2d(in_ch, width, kernel_size=3, stride=1,
                                         padding=1, bias=False, K=K,
                                         tau_init=tau_init,
                                         gating_mode=gating_mode),
                           nn.BatchNorm2d(width)]
            else:
                layers += [nn.Conv2d(in_ch, width, 3, padding=1, bias=False),
                           nn.BatchNorm2d(width), nn.ReLU(inplace=True)]
            in_ch = width
            if i in pools:
                layers.append(nn.MaxPool2d(2, 2))
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(width, num_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01); nn.init.zeros_(m.bias)
            # KBranchConv2d initialises its own weights and (theta, log_tau).

    def n_conv(self) -> int:
        return self.depth

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)).flatten(1))


def vgg_tgl(depth: int, K: int = 2, tau_init: float = 1.0,
            gating_mode: str = 'per_channel', num_classes: int = 10,
            width: int = WIDTH_DEFAULT) -> UniformVGG:
    return UniformVGG(depth, num_classes, width, tgl=True, K=K,
                      tau_init=tau_init, gating_mode=gating_mode)


def vgg_relu(depth: int, num_classes: int = 10,
             width: int = WIDTH_DEFAULT) -> UniformVGG:
    return UniformVGG(depth, num_classes, width, tgl=False)
