"""
KBranchConv2d - K-branch convolution implementing TGL Eq. 4 (multiplicative family).

Implements the proper TGL formulation with K separate weight matrices:

    a_j = sum_i sum_k [ g_k(x_i) * w_ji^(k) * x_i ] + b_j       (Eq. 4, c=0)

Equivalently:
    y = sum_k  Conv2d( g_k(x) * x,  W_k )

Efficient implementation via grouped convolution:
    1. Compute gates g_k(x) for each k:  [B, C_in, H, W] -> [B, K, C_in, H, W]
    2. Form gated inputs: gated_k = g_k(x) * x
    3. Concat along channel dim: [B, K*C_in, H, W]
    4. Single grouped conv (groups=K): weight [K*C_out, C_in, kH, kW]
    5. Reshape [B, K, C_out, H', W'], sum over K -> [B, C_out, H', W']

For K=2 with theta=0, tau->inf, W_0=0: reduces to Conv2d(ReLU(x), W_1).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .gating import compute_gates_general


class KBranchConv2d(nn.Module):
    """
    K-branch Conv2d with per-element gating (TGL Eq. 4, multiplicative family).

    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        kernel_size: Convolution kernel size
        stride: Convolution stride
        padding: Convolution padding
        bias: Whether to include bias
        K: Number of branches (2=ReLU-like, 3=hardtanh-like, etc.)
        tau_init: Initial temperature/sharpness for gating
        gating_mode: 'module' (scalar theta,tau) or 'per_channel' (per input channel)
    """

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

        # K weight matrices stored as one tensor [K*out_channels, in_channels, kH, kW]
        self.weight = nn.Parameter(
            torch.empty(K * out_channels, in_channels, kernel_size, kernel_size)
        )

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)

        # Gating parameters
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
            start = k * self.out_channels
            end = (k + 1) * self.out_channels
            nn.init.kaiming_normal_(self.weight[start:end])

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

    def _compute_gates(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        if self.gating_mode == 'module':
            x_flat = x.permute(0, 2, 3, 1).reshape(-1, C)
            gates = compute_gates_general(x_flat, self.theta, self.tau, self.K)
            gates = gates.reshape(B, H, W, C, self.K).permute(0, 4, 3, 1, 2)
        elif self.gating_mode == 'per_channel':
            x_flat = x.permute(0, 2, 3, 1).reshape(-1, C)
            gates = compute_gates_general(x_flat, self.theta, self.tau, self.K)
            gates = gates.reshape(B, H, W, C, self.K).permute(0, 4, 3, 1, 2)

        return gates

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C_in, H, W = x.shape

        gates = self._compute_gates(x)

        x_expanded = x.unsqueeze(1)
        gated = gates * x_expanded
        gated = gated.reshape(B, self.K * C_in, H, W)

        y_grouped = F.conv2d(gated, self.weight, bias=None,
                             stride=self.stride, padding=self.padding, groups=self.K)

        H_out, W_out = y_grouped.shape[2], y_grouped.shape[3]
        y = y_grouped.reshape(B, self.K, self.out_channels, H_out, W_out)
        y = y.sum(dim=1)

        if self.bias is not None:
            y = y + self.bias.reshape(1, -1, 1, 1)

        return y

    def extra_repr(self) -> str:
        return (
            f"{self.in_channels}, {self.out_channels}, "
            f"kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding}, "
            f"K={self.K}, gating={self.gating_mode}, "
            f"bias={self.bias is not None}"
        )
