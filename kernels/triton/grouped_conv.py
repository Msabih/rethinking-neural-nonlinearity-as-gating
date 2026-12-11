"""TGLGroupedConv2d — Triton-accelerated TGL grouped conv (one kernel call per group)."""

import math
import torch
import torch.nn as nn

from .kernel import tgl_perweight_soft
from ._reshape import _pair, im2col_2d, compute_output_size_2d


class TGLGroupedConv2d(nn.Module):
    """
    TGL Grouped Conv2d: runs the Triton kernel once per group.

    Each group: I_g = (in_channels/groups)*kH*kW, O_g = out_channels/groups.

    Input:  [B, C_in, H, W]
    Output: [B, C_out, Ho, Wo]
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, groups=2, bias=True, tau_init=1.0):
        super().__init__()
        assert in_channels % groups == 0 and out_channels % groups == 0
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride)
        self.padding = _pair(padding)
        self.dilation = _pair(dilation)
        self.groups = groups

        C_per_g = in_channels // groups
        O_per_g = out_channels // groups
        I_g = C_per_g * self.kernel_size[0] * self.kernel_size[1]

        # Per-group weights: [G, O_per_g, I_g]
        self.W1 = nn.Parameter(torch.empty(groups, O_per_g, I_g))
        self.W2 = nn.Parameter(torch.empty(groups, O_per_g, I_g))
        self.theta = nn.Parameter(torch.zeros(groups, O_per_g, I_g))
        self.log_tau = nn.Parameter(torch.full((groups, O_per_g, I_g), math.log(tau_init)))

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)

        self._init_weights()

    def _init_weights(self):
        for g in range(self.groups):
            nn.init.kaiming_uniform_(self.W1[g], a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.W2[g], a=math.sqrt(5))
        if self.bias is not None:
            C_per_g = self.in_channels // self.groups
            fan_in = C_per_g * self.kernel_size[0] * self.kernel_size[1]
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    @property
    def tau(self):
        return self.log_tau.exp()

    def forward(self, x):
        B, C, H, W = x.shape
        Ho, Wo = compute_output_size_2d(H, W, self.kernel_size, self.stride,
                                         self.padding, self.dilation)
        G = self.groups
        C_per_g = C // G
        tau = self.tau

        outputs = []
        for g in range(G):
            x_g = x[:, g * C_per_g:(g + 1) * C_per_g, :, :]
            x_col_g = im2col_2d(x_g, self.kernel_size, self.stride,
                                self.padding, self.dilation)
            y_g = tgl_perweight_soft(x_col_g, self.W1[g], self.W2[g],
                                     self.theta[g], tau[g])
            outputs.append(y_g)

        y_flat = torch.cat(outputs, dim=-1)  # [B*Ho*Wo, O]
        y = y_flat.reshape(B, Ho, Wo, self.out_channels).permute(0, 3, 1, 2)

        if self.bias is not None:
            y = y + self.bias.view(1, -1, 1, 1)
        return y

    def extra_repr(self):
        return (f'in_channels={self.in_channels}, out_channels={self.out_channels}, '
                f'kernel_size={self.kernel_size}, groups={self.groups}, bias={self.bias is not None}')
