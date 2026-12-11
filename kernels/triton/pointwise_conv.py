"""TGL Pointwise (1x1) Conv — no unfold needed, just reshape spatial dims."""

import math
import torch
import torch.nn as nn

from .kernel import tgl_perweight_soft


class TGLPointwiseConv2d(nn.Module):
    """
    TGL 1x1 Conv2d: reshape [B,C,H,W] -> [B*H*W, C], run kernel, reshape back.
    No F.unfold overhead.

    Input:  [B, C_in, H, W]
    Output: [B, C_out, H, W]
    """

    def __init__(self, in_channels, out_channels, bias=True, tau_init=1.0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.W1 = nn.Parameter(torch.empty(out_channels, in_channels))
        self.W2 = nn.Parameter(torch.empty(out_channels, in_channels))
        self.theta = nn.Parameter(torch.zeros(out_channels, in_channels))
        self.log_tau = nn.Parameter(torch.full((out_channels, in_channels), math.log(tau_init)))

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)

        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_uniform_(self.W1, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.W2, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1 / math.sqrt(self.in_channels)
            nn.init.uniform_(self.bias, -bound, bound)

    @property
    def tau(self):
        return self.log_tau.exp()

    def forward(self, x):
        B, C, H, W = x.shape
        x_flat = x.permute(0, 2, 3, 1).reshape(-1, C)  # [B*H*W, C]
        y_flat = tgl_perweight_soft(x_flat, self.W1, self.W2, self.theta, self.tau)
        y = y_flat.reshape(B, H, W, self.out_channels).permute(0, 3, 1, 2)

        if self.bias is not None:
            y = y + self.bias.view(1, -1, 1, 1)
        return y

    @classmethod
    def from_conv2d_activation(cls, conv, activation='relu', tau=100.0):
        """Create from 1x1 nn.Conv2d + activation."""
        assert conv.kernel_size == (1, 1) or conv.kernel_size == 1
        layer = cls(conv.in_channels, conv.out_channels,
                    bias=conv.bias is not None, tau_init=tau)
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
        return f'in_channels={self.in_channels}, out_channels={self.out_channels}, bias={self.bias is not None}'


class TGLPointwiseConv1d(nn.Module):
    """
    TGL 1x1 Conv1d: reshape [B,C,L] -> [B*L, C], run kernel, reshape back.

    Input:  [B, C_in, L]
    Output: [B, C_out, L]
    """

    def __init__(self, in_channels, out_channels, bias=True, tau_init=1.0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.W1 = nn.Parameter(torch.empty(out_channels, in_channels))
        self.W2 = nn.Parameter(torch.empty(out_channels, in_channels))
        self.theta = nn.Parameter(torch.zeros(out_channels, in_channels))
        self.log_tau = nn.Parameter(torch.full((out_channels, in_channels), math.log(tau_init)))

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)

        nn.init.kaiming_uniform_(self.W1, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.W2, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1 / math.sqrt(in_channels)
            nn.init.uniform_(self.bias, -bound, bound)

    @property
    def tau(self):
        return self.log_tau.exp()

    def forward(self, x):
        B, C, L = x.shape
        x_flat = x.permute(0, 2, 1).reshape(-1, C)  # [B*L, C]
        y_flat = tgl_perweight_soft(x_flat, self.W1, self.W2, self.theta, self.tau)
        y = y_flat.reshape(B, L, self.out_channels).permute(0, 2, 1)

        if self.bias is not None:
            y = y + self.bias.view(1, -1, 1)
        return y
