"""TGLConv2d — Triton-accelerated TGL Conv2d via im2col (K=2, per-weight gating)."""

import math
import torch
import torch.nn as nn

from .kernel import tgl_perweight_soft
from ._reshape import _pair, im2col_2d, compute_output_size_2d


class TGLConv2d(nn.Module):
    """
    TGL Conv2d: im2col -> TGL kernel -> reshape to spatial output.

    Weight shape: [out_channels, in_channels * kH * kW] (flattened kernel).
    Theta, tau: same shape as weight.

    Input:  [B, C_in, H, W]
    Output: [B, C_out, Ho, Wo]

    Note: groups must be 1. Use TGLGroupedConv2d for groups > 1.
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, bias=True, tau_init=1.0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride)
        self.padding = _pair(padding)
        self.dilation = _pair(dilation)

        I = in_channels * self.kernel_size[0] * self.kernel_size[1]
        O = out_channels

        self.W1 = nn.Parameter(torch.empty(O, I))
        self.W2 = nn.Parameter(torch.empty(O, I))
        self.theta = nn.Parameter(torch.zeros(O, I))
        self.log_tau = nn.Parameter(torch.full((O, I), math.log(tau_init)))

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)

        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_uniform_(self.W1, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.W2, a=math.sqrt(5))
        if self.bias is not None:
            fan_in = self.in_channels * self.kernel_size[0] * self.kernel_size[1]
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    @property
    def tau(self):
        return self.log_tau.exp()

    def forward(self, x):
        B, C, H, W = x.shape
        Ho, Wo = compute_output_size_2d(H, W, self.kernel_size, self.stride,
                                         self.padding, self.dilation)

        x_col = im2col_2d(x, self.kernel_size, self.stride, self.padding, self.dilation)
        y_flat = tgl_perweight_soft(x_col, self.W1, self.W2, self.theta, self.tau)
        y = y_flat.reshape(B, Ho, Wo, self.out_channels).permute(0, 3, 1, 2)

        if self.bias is not None:
            y = y + self.bias.view(1, -1, 1, 1)
        return y

    @classmethod
    def from_conv2d_activation(cls, conv, activation='relu', tau=100.0):
        """Create from nn.Conv2d + activation for equivalence init."""
        assert conv.groups == 1, "Use TGLGroupedConv2d for groups > 1"
        layer = cls(conv.in_channels, conv.out_channels, conv.kernel_size,
                    stride=conv.stride, padding=conv.padding, dilation=conv.dilation,
                    bias=conv.bias is not None, tau_init=tau)

        # Flatten conv weight [O, C, kH, kW] -> [O, C*kH*kW]
        W = conv.weight.data.reshape(conv.out_channels, -1).clone()

        with torch.no_grad():
            if activation == 'relu':
                layer.W1.copy_(W)
                layer.W2.zero_()
            elif activation == 'leaky_relu':
                layer.W1.copy_(W)
                layer.W2.copy_(0.01 * W)
            elif activation == 'gelu':
                layer.W1.copy_(W)
                layer.W2.zero_()
                layer.log_tau.fill_(math.log(1.702))
            else:
                layer.W1.copy_(W)
                layer.W2.copy_(W)

            layer.theta.zero_()
            layer.log_tau.fill_(math.log(tau))

            if conv.bias is not None and layer.bias is not None:
                layer.bias.copy_(conv.bias.data)

        return layer

    def extra_repr(self):
        return (f'in_channels={self.in_channels}, out_channels={self.out_channels}, '
                f'kernel_size={self.kernel_size}, stride={self.stride}, '
                f'padding={self.padding}, dilation={self.dilation}, bias={self.bias is not None}')
