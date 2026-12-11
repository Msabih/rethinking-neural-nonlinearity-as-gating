"""
TGLActivation - Trainable TGL activation module.

This is a thin wrapper around tsl_core.TSL that provides explicit control
over trainability of theta (thresholds) and tau (sharpness).

Key difference from tsl_core.TSL:
- TGLActivation allows configuring trainability at construction time
- Provides convenience methods for freezing/unfreezing parameters
- Optimized for training experiments (E1-E4)
"""

import torch
import torch.nn as nn
import math

from .tsl_core import TSLConfig, TSL, SoftGate, HardGate


class TGLActivation(nn.Module):
    """
    Trainable TGL activation for experiments.

    This wraps TSL with explicit trainability control for:
    - theta (thresholds): trainable or fixed
    - tau (sharpness): trainable, fixed, or scheduled
    - scales/offsets: typically fixed

    Args:
        K: Number of branches (2 for ReLU-like, 3 for Hardtanh-like)
        init_activation: Initialize from activation name ('relu', 'gelu', etc.)
        mode: 'soft' or 'hard' gating
        theta_trainable: Whether thresholds are nn.Parameter
        tau_trainable: Whether sharpness is nn.Parameter
        tau_init: Initial sharpness value
        theta_init: Initial threshold(s), defaults from activation
    """

    def __init__(
        self,
        K: int = 2,
        init_activation: str = 'relu',
        mode: str = 'soft',
        theta_trainable: bool = False,
        tau_trainable: bool = False,
        tau_init: float = None,
        theta_init: list = None,
        scales_trainable: bool = False,
    ):
        super().__init__()

        self.K = K
        self.mode = mode
        self.init_activation = init_activation

        config = TSLConfig.from_activation(init_activation, mode=mode)

        if K != config.K:
            if K == 2:
                config.thresholds = [0.0]
                config.branch_scales = [0.0, 1.0]
                config.branch_offsets = [0.0, 0.0]
            elif K == 3:
                config.thresholds = [-1.0, 1.0]
                config.branch_scales = [0.0, 1.0, 0.0]
                config.branch_offsets = [-1.0, 0.0, 1.0]
            elif K == 4:
                config.thresholds = [-1.0, 0.0, 1.0]
                config.branch_scales = [0.0, 0.5, 1.0, 0.5]
                config.branch_offsets = [0.0, 0.0, 0.0, 0.0]
            elif K > 4:
                config.thresholds = [float(i) / (K-1) * 2 - 1 for i in range(K-1)]
                config.branch_scales = [float(i) / (K-1) for i in range(K)]
                config.branch_offsets = [0.0] * K
            config.K = K

        thresholds = theta_init if theta_init is not None else config.thresholds
        if isinstance(thresholds, (int, float)):
            thresholds = [float(thresholds)] * (K - 1)
        thresholds = torch.tensor(thresholds, dtype=torch.float32)

        if theta_trainable:
            self.thresholds = nn.Parameter(thresholds)
        else:
            self.register_buffer('thresholds', thresholds)

        scales = config.branch_scales
        if isinstance(scales, (int, float)):
            scales = [float(scales)] * K
        scales = torch.tensor(scales, dtype=torch.float32)

        if scales_trainable:
            self.scales = nn.Parameter(scales)
        else:
            self.register_buffer('scales', scales)

        offsets = config.branch_offsets
        if isinstance(offsets, (int, float)):
            offsets = [float(offsets)] * K
        self.register_buffer('offsets', torch.tensor(offsets, dtype=torch.float32))

        if tau_init is None:
            tau_init = config.init_sharpness

        log_tau = math.log(max(tau_init, 1e-6))
        if tau_trainable:
            self.log_tau = nn.Parameter(torch.tensor(log_tau))
        else:
            self.register_buffer('log_tau', torch.tensor(log_tau))

        if config.use_saturation:
            self.register_buffer('saturation_min', torch.tensor(config.saturation_min))
            self.register_buffer('saturation_max', torch.tensor(config.saturation_max))
            self.use_saturation = True
        else:
            self.use_saturation = False

        self._theta_trainable = theta_trainable
        self._tau_trainable = tau_trainable
        self._scales_trainable = scales_trainable

    @property
    def tau(self):
        return self.log_tau.exp()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tau = self.tau

        if self.K == 2:
            theta = self.thresholds[0]

            if self.mode == 'soft':
                gate = torch.sigmoid(tau * (x - theta))
            else:
                gate = (x >= theta).float()

            b0 = self.scales[0] * x + self.offsets[0]
            b1 = self.scales[1] * x + self.offsets[1]

            output = (1 - gate) * b0 + gate * b1

        elif self.K == 3:
            t0, t1 = self.thresholds[0], self.thresholds[1]

            if self.mode == 'soft':
                g_low = torch.sigmoid(tau * (t0 - x))
                g_high = torch.sigmoid(tau * (x - t1))
                g_mid = torch.sigmoid(tau * (x - t0)) * torch.sigmoid(tau * (t1 - x))

                gates = torch.stack([g_low, g_mid, g_high], dim=-1)
                gates = gates / (gates.sum(dim=-1, keepdim=True) + 1e-7)
            else:
                g_low = (x < t0).float()
                g_high = (x > t1).float()
                g_mid = 1.0 - g_low - g_high
                gates = torch.stack([g_low, g_mid, g_high], dim=-1)

            branches = torch.stack([
                self.scales[i] * x + self.offsets[i] for i in range(3)
            ], dim=-1)

            output = (gates * branches).sum(dim=-1)

        else:
            gates_list = []

            if self.mode == 'soft':
                gates_list.append(torch.sigmoid(tau * (self.thresholds[0] - x)))

                for i in range(self.K - 2):
                    left = torch.sigmoid(tau * (x - self.thresholds[i]))
                    right = torch.sigmoid(tau * (self.thresholds[i+1] - x))
                    gates_list.append(left * right)

                gates_list.append(torch.sigmoid(tau * (x - self.thresholds[-1])))

                gates = torch.stack(gates_list, dim=-1)
                gates = gates / (gates.sum(dim=-1, keepdim=True) + 1e-7)
            else:
                gates_list.append((x < self.thresholds[0]).float())
                for i in range(self.K - 2):
                    in_region = ((x >= self.thresholds[i]) & (x < self.thresholds[i+1])).float()
                    gates_list.append(in_region)
                gates_list.append((x >= self.thresholds[-1]).float())
                gates = torch.stack(gates_list, dim=-1)

            branches = torch.stack([
                self.scales[i] * x + self.offsets[i] for i in range(self.K)
            ], dim=-1)

            output = (gates * branches).sum(dim=-1)

        if self.use_saturation:
            output = torch.clamp(output, self.saturation_min, self.saturation_max)

        return output

    def freeze_theta(self):
        if isinstance(self.thresholds, nn.Parameter):
            self.thresholds.requires_grad = False

    def unfreeze_theta(self):
        if isinstance(self.thresholds, nn.Parameter):
            self.thresholds.requires_grad = True

    def freeze_tau(self):
        if isinstance(self.log_tau, nn.Parameter):
            self.log_tau.requires_grad = False

    def unfreeze_tau(self):
        if isinstance(self.log_tau, nn.Parameter):
            self.log_tau.requires_grad = True

    def set_tau(self, tau: float):
        with torch.no_grad():
            self.log_tau.fill_(math.log(max(tau, 1e-6)))

    def set_mode(self, mode: str):
        self.mode = mode

    def extra_repr(self) -> str:
        return (f"K={self.K}, mode={self.mode}, init={self.init_activation}, "
                f"theta_train={self._theta_trainable}, tau_train={self._tau_trainable}, "
                f"tau={self.tau.item():.2f}")


def count_tgl_params(model: nn.Module) -> dict:
    """Count TGL-specific parameters in a model"""
    stats = {
        'num_tgl': 0,
        'theta_params': 0,
        'tau_params': 0,
        'scale_params': 0,
        'theta_trainable': 0,
        'tau_trainable': 0,
    }

    for module in model.modules():
        if isinstance(module, TGLActivation):
            stats['num_tgl'] += 1
            stats['theta_params'] += module.thresholds.numel()
            stats['tau_params'] += 1
            stats['scale_params'] += module.scales.numel()

            if module._theta_trainable:
                stats['theta_trainable'] += module.thresholds.numel()
            if module._tau_trainable:
                stats['tau_trainable'] += 1

    return stats
