"""
Per-Connection Gating Layers.

Implements gating at three granularity levels:
- Module: 1 theta,tau shared across all connections
- Channel: 1 theta,tau per output channel
- Connection: 1 theta,tau per weight

Canonical source for PerConnectionLinear, ChannelGatingLinear,
UntiedPerConnectionConv2d, PerConnectionConv2d.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PerConnectionLinear(nn.Module):
    """
    Linear layer with per-connection gating parameters.

    Each weight w_ji has its own theta_ji, tau_ji controlling when that
    connection is active.

    Forward:
        For each output j:
            y_j = Sigma_i W_ji * gate_ji(x_i) * x_i

        where gate_ji = sigma(tau_ji * (x_i - theta_ji))
    """

    def __init__(self, in_features, out_features, K=2,
                 tau_init=1.0, theta_init=0.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.K = K

        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
        self.bias = nn.Parameter(torch.zeros(out_features))

        self.theta = nn.Parameter(torch.ones(out_features, in_features) * theta_init)
        self.log_tau = nn.Parameter(torch.ones(out_features, in_features) * math.log(tau_init))

        self.register_buffer('scale_neg', torch.tensor(0.0))
        self.register_buffer('scale_pos', torch.tensor(1.0))

    @property
    def tau(self):
        return self.log_tau.exp()

    def forward(self, x):
        batch_size = x.size(0)

        x_expanded = x.unsqueeze(1).expand(batch_size, self.out_features, self.in_features)

        logits = self.tau * (x_expanded - self.theta)
        gates = torch.sigmoid(logits)

        branch_neg = self.scale_neg * x_expanded
        branch_pos = self.scale_pos * x_expanded

        gated_input = (1 - gates) * branch_neg + gates * branch_pos

        output = (self.weight.unsqueeze(0) * gated_input).sum(dim=2)

        output = output + self.bias

        return output


class ChannelGatingLinear(nn.Module):
    """
    Linear layer with per-channel gating (intermediate granularity).

    Each output channel has its own theta,tau (shared across all inputs).
    """

    def __init__(self, in_features, out_features, K=2,
                 tau_init=1.0, theta_init=0.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.K = K

        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
        self.bias = nn.Parameter(torch.zeros(out_features))

        self.theta = nn.Parameter(torch.ones(out_features) * theta_init)
        self.log_tau = nn.Parameter(torch.ones(out_features) * math.log(tau_init))

        self.register_buffer('scale_neg', torch.tensor(0.0))
        self.register_buffer('scale_pos', torch.tensor(1.0))

    @property
    def tau(self):
        return self.log_tau.exp()

    def forward(self, x):
        batch_size = x.size(0)

        x_mean = x.mean(dim=1, keepdim=True)

        logits = self.tau.unsqueeze(0) * (x_mean - self.theta.unsqueeze(0))
        gates = torch.sigmoid(logits)

        output = F.linear(x, self.weight)

        output = (1 - gates.unsqueeze(2)) * (self.scale_neg * output) + \
                 gates.unsqueeze(2) * (self.scale_pos * output)
        output = output.squeeze(2)

        output = output + self.bias

        return output


class UntiedPerConnectionConv2d(nn.Module):
    """
    Conv2d with K untied weight branches + per-connection gating (TRUE Level 3/4).

    Combines:
    - K separate weight matrices (untied mode)
    - Per-(output,input)-channel theta, tau, s, c for each branch
    """

    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, K=2, tau_init=1.0, theta_init=0.0,
                 trainable_scales=False, trainable_offsets=False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride
        self.padding = padding
        self.K = K
        self.trainable_scales = trainable_scales
        self.trainable_offsets = trainable_offsets

        self.weights = nn.ParameterList([
            nn.Parameter(torch.randn(out_channels, in_channels, *self.kernel_size) * 0.01)
            for _ in range(K)
        ])
        self.bias = nn.Parameter(torch.zeros(out_channels))

        self.theta = nn.Parameter(torch.zeros(K, out_channels, in_channels))
        for k in range(K):
            self.theta.data[k] = theta_init + (k - K//2) * 0.5

        self.log_tau = nn.Parameter(torch.ones(K, out_channels, in_channels) * math.log(tau_init))

        if trainable_scales:
            init_scales = torch.linspace(0.0, 1.0, K).view(K, 1, 1).expand(K, out_channels, in_channels)
            self.scales = nn.Parameter(init_scales.clone())
        else:
            scales = torch.linspace(0.0, 1.0, K).view(K, 1, 1).expand(K, out_channels, in_channels)
            self.register_buffer('scales', scales)

        if trainable_offsets:
            self.offsets = nn.Parameter(torch.zeros(K, out_channels, in_channels))
        else:
            self.register_buffer('offsets', torch.zeros(K, out_channels, in_channels))

    @property
    def tau(self):
        return self.log_tau.exp()

    def forward(self, x):
        batch, C_in, H, W = x.size()

        x_stats = x.mean(dim=(2, 3))

        x_stats_exp = x_stats.unsqueeze(1).unsqueeze(1)
        theta_exp = self.theta.unsqueeze(0)
        tau_exp = self.tau.unsqueeze(0)

        logits = tau_exp * (x_stats_exp - theta_exp)
        gates_raw = torch.sigmoid(logits)

        scales_exp = self.scales.unsqueeze(0)
        offsets_exp = self.offsets.unsqueeze(0)
        gates = gates_raw * scales_exp + offsets_exp

        gates_agg = gates.mean(dim=3)

        gates_norm = F.softmax(gates_agg, dim=1)

        outputs = []
        for k in range(self.K):
            out_k = F.conv2d(x, self.weights[k], bias=None, stride=self.stride, padding=self.padding)

            gate_k = gates_norm[:, k, :].unsqueeze(2).unsqueeze(3)
            out_k = out_k * gate_k
            outputs.append(out_k)

        out = sum(outputs)
        out = out + self.bias.view(1, -1, 1, 1)

        return out


class PerConnectionConv2d(nn.Module):
    """
    Conv2d with per-connection gating parameters (SINGLE weight matrix).

    NOTE: This uses K=1 weight matrix, not K untied weights!
    For true Level 3/4, see UntiedPerConnectionConv2d.
    """

    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, K=2, tau_init=1.0, theta_init=0.0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride
        self.padding = padding
        self.K = K

        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, *self.kernel_size) * 0.01
        )
        self.bias = nn.Parameter(torch.zeros(out_channels))

        self.theta = nn.Parameter(torch.ones(out_channels, in_channels) * theta_init)
        self.log_tau = nn.Parameter(torch.ones(out_channels, in_channels) * math.log(tau_init))

        self.register_buffer('scale_neg', torch.tensor(0.0))
        self.register_buffer('scale_pos', torch.tensor(1.0))

    @property
    def tau(self):
        return self.log_tau.exp()

    def forward(self, x):
        batch, C_in, H, W = x.size()

        x_stats = x.mean(dim=(2, 3))

        x_stats_exp = x_stats.unsqueeze(1)
        theta_exp = self.theta.unsqueeze(0)
        tau_exp = self.tau.unsqueeze(0)

        logits = tau_exp * (x_stats_exp - theta_exp)
        gates = torch.sigmoid(logits)

        out = F.conv2d(x, self.weight, bias=None, stride=self.stride, padding=self.padding)

        gate_combined = gates.mean(dim=2)

        out = out * gate_combined.unsqueeze(2).unsqueeze(3)

        out = out + self.bias.view(1, -1, 1, 1)

        return out


def count_params_by_granularity(in_features, out_features):
    """Calculate overhead for each granularity"""

    weight_params = in_features * out_features

    module_overhead = 6
    channel_overhead = out_features * 6
    connection_overhead = in_features * out_features * 6

    print(f"Layer: {in_features} -> {out_features}")
    print(f"  Weights: {weight_params:,}")
    print(f"  Module overhead: {module_overhead} ({module_overhead/weight_params*100:.4f}%)")
    print(f"  Channel overhead: {channel_overhead:,} ({channel_overhead/weight_params*100:.2f}%)")
    print(f"  Connection overhead: {connection_overhead:,} ({connection_overhead/weight_params*100:.0f}%)")
    print()
