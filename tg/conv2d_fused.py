"""
KBranchConv2d (fused single-GEMM variant).

Same math as KBranchConv2d but stores weights as [C_out, K*C_in, kH, kW]
and uses a single regular conv2d instead of grouped conv + sum.

    y = Conv2d(concat(g_0(x)*x, g_1(x)*x, ..., g_{K-1}(x)*x),  W_big)

where W_big[j, k*C_in + i] = W_k[j, i].

One cuDNN GEMM dispatch per layer. No reshape, no sum.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .gating import compute_gates_general


class KBranchConv2dFused(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        bias: bool = False,
        K: int = 2,
        tau_init: float = 1.0,
        gating_mode: str = 'module',
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.K = K
        self.gating_mode = gating_mode

        self.weight = nn.Parameter(
            torch.empty(out_channels, K * in_channels, kernel_size, kernel_size)
        )

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)

        if gating_mode == 'module':
            theta_shape = (K - 1,)
            tau_shape = ()
        elif gating_mode == 'per_channel':
            theta_shape = (K - 1, in_channels)
            tau_shape = (in_channels,)
        else:
            raise ValueError(f"Unknown gating_mode: {gating_mode}")

        self.theta = nn.Parameter(torch.zeros(*theta_shape))
        self.log_tau = nn.Parameter(torch.full(tau_shape, math.log(tau_init)))

        self._init_weights()
        self._init_thresholds()

    def _init_weights(self):
        for k in range(self.K):
            start = k * self.in_channels
            end = (k + 1) * self.in_channels
            nn.init.kaiming_normal_(self.weight[:, start:end])

    def _init_thresholds(self):
        with torch.no_grad():
            if self.K == 2:
                self.theta.fill_(0.0)
            elif self.K == 3:
                if self.gating_mode == 'per_channel':
                    self.theta[0].fill_(-1.0)
                    self.theta[1].fill_(1.0)
                else:
                    self.theta[0] = -1.0
                    self.theta[1] = 1.0
            else:
                for i in range(self.K - 1):
                    val = -1.0 + 2.0 * (i + 1) / self.K
                    if self.gating_mode == 'per_channel':
                        self.theta[i].fill_(val)
                    else:
                        self.theta[i] = val

    @property
    def tau(self):
        return self.log_tau.exp()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C_in, H, W = x.shape

        x_flat = x.permute(0, 2, 3, 1).reshape(-1, C_in)
        gates = compute_gates_general(x_flat, self.theta, self.tau, self.K)
        gates = gates.reshape(B, H, W, C_in, self.K).permute(0, 4, 3, 1, 2)

        x_expanded = x.unsqueeze(1)
        gated = gates * x_expanded
        gated = gated.reshape(B, self.K * C_in, H, W)

        return F.conv2d(gated, self.weight, self.bias,
                        stride=self.stride, padding=self.padding)

    def extra_repr(self) -> str:
        return (
            f"{self.in_channels}, {self.out_channels}, "
            f"kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding}, "
            f"K={self.K}, gating={self.gating_mode}, fused=True"
        )
