"""TGLConv1d — Triton-accelerated TGL Conv1d via 1D unfold (K=2, per-weight gating)."""

import math
import torch
import torch.nn as nn

from .kernel import tgl_perweight_soft
from ._reshape import im2col_1d


class TGLConv1d(nn.Module):
    """
    TGL Conv1d: 1D unfold -> TGL kernel -> reshape.

    Weight shape: [out_channels, in_channels * kernel_size] (flattened).

    Input:  [B, C_in, L]
    Output: [B, C_out, Lo]
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, bias=True, tau_init=1.0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

        I = in_channels * kernel_size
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
            bound = 1 / math.sqrt(self.in_channels * self.kernel_size)
            nn.init.uniform_(self.bias, -bound, bound)

    @property
    def tau(self):
        return self.log_tau.exp()

    def forward(self, x):
        B, C, L = x.shape
        Lo = (L + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1

        x_col = im2col_1d(x, self.kernel_size, self.stride, self.padding, self.dilation)
        y_flat = tgl_perweight_soft(x_col, self.W1, self.W2, self.theta, self.tau)
        y = y_flat.reshape(B, Lo, self.out_channels).permute(0, 2, 1)

        if self.bias is not None:
            y = y + self.bias.view(1, -1, 1)
        return y

    @classmethod
    def from_conv1d_activation(cls, conv, activation='relu', tau=100.0):
        """Create from nn.Conv1d + activation for equivalence init."""
        layer = cls(conv.in_channels, conv.out_channels, conv.kernel_size[0],
                    stride=conv.stride[0], padding=conv.padding[0],
                    dilation=conv.dilation[0], bias=conv.bias is not None, tau_init=tau)

        W = conv.weight.data.reshape(conv.out_channels, -1).clone()

        with torch.no_grad():
            if activation == 'relu':
                layer.W1.copy_(W)
                layer.W2.zero_()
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
                f'padding={self.padding}, bias={self.bias is not None}')
