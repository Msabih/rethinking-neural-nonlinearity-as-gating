"""
ResNet-TGL for CIFAR-10: proper 3-stage CIFAR ResNet with TGL K-branch convolutions.

Implements the full TGL formulation (paper Eq. 4, multiplicative family):
    a_j = sum_i sum_k  g_k(x_i) * w_ji^(k) * x_i  + b_j

Each conv layer has K independent weight matrices. Gates g_k are computed on
the input and select among K affine branches per element. Efficient grouped
convolution merges K matmuls into a single cuDNN call.

Depth is controlled via num_blocks per stage:
  ResNet-8:  [1,1,1] =  75K params (baseline, K=1)
  ResNet-14: [2,2,2] = 173K params
  ResNet-20: [3,3,3] = 270K params (standard)
  ResNet-26: [4,4,4] = 366K params
  ResNet-32: [5,5,5] = 464K params
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init

from tg.conv2d import KBranchConv2d


class Cifar10Shortcut(nn.Module):
    def __init__(self, planes):
        super().__init__()
        self.planes = planes

    def forward(self, x):
        return F.pad(x[:, :, ::2, ::2],
                     (0, 0, 0, 0, self.planes // 4, self.planes // 4), "constant", 0)


class TGLBasicBlock(nn.Module):
    """BasicBlock with TGL K-branch convolutions instead of ReLU + standard conv.

    Standard ResNet block:
        conv1 -> bn1 -> relu -> conv2 -> bn2 -> +shortcut -> relu

    TGL block (K-branch convolutions absorb the activation):
        kconv1(x) -> bn1 -> kconv2(...) -> bn2 -> +shortcut

    Each KBranchConv2d computes:  y = sum_k Conv(g_k(x)*x, W_k)
    The gating replaces the explicit activation function.
    """

    def __init__(self, in_planes, planes, stride=1, K=2, tau_init=1.0, gating_mode='module'):
        super().__init__()
        self.conv1 = KBranchConv2d(in_planes, planes, kernel_size=3, stride=stride,
                                    padding=1, bias=False, K=K, tau_init=tau_init,
                                    gating_mode=gating_mode)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = KBranchConv2d(planes, planes, kernel_size=3, stride=1,
                                    padding=1, bias=False, K=K, tau_init=tau_init,
                                    gating_mode=gating_mode)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = Cifar10Shortcut(planes)

    def forward(self, x):
        # conv1 includes gating — no explicit activation needed
        out = self.bn1(self.conv1(x))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return out


class ResNetTGL(nn.Module):
    """
    CIFAR-10 ResNet with TGL K-branch convolutions.

    Args:
        num_blocks: list of 3 ints, blocks per stage
        num_classes: output classes
        K: number of branches per conv (2=ReLU-like, 3=hardtanh-like, etc.)
        tau_init: initial sharpness
        gating_mode: 'module' (scalar theta,tau) or 'per_channel'
    """

    def __init__(self, num_blocks, num_classes=10, K=2, tau_init=1.0, gating_mode='module'):
        super().__init__()
        self.in_planes = 16
        self.K = K
        self.tau_init = tau_init
        self.gating_mode = gating_mode

        # Stem: standard conv + K-branch doesn't help on 3-channel input
        self.conv1 = nn.Conv2d(3, 16, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)

        self.layer1 = self._make_layer(16, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(32, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(64, num_blocks[2], stride=2)
        self.linear = nn.Linear(64, num_classes)

        self.apply(self._init_weights)

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(TGLBasicBlock(self.in_planes, planes, s,
                                         K=self.K, tau_init=self.tau_init,
                                         gating_mode=self.gating_mode))
            self.in_planes = planes
        return nn.Sequential(*layers)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            init.kaiming_normal_(m.weight)
        # KBranchConv2d handles its own init

    def forward(self, x):
        # Stem uses standard ReLU (only 3 input channels, K-branch not useful)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.avg_pool2d(out, out.size(3))
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out


BLOCKS_MAP = {
    8: [1, 1, 1],
    14: [2, 2, 2],
    20: [3, 3, 3],
    26: [4, 4, 4],
    32: [5, 5, 5],
    44: [7, 7, 7],
    56: [9, 9, 9],
}


def resnet_tgl(depth=20, K=2, **kwargs):
    """Create CIFAR ResNet-TGL at given depth with K branches."""
    if depth not in BLOCKS_MAP:
        raise ValueError(f"Depth {depth} not supported. Use one of {list(BLOCKS_MAP.keys())}")
    return ResNetTGL(BLOCKS_MAP[depth], K=K, **kwargs)
