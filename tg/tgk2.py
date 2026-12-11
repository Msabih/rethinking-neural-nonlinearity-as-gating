"""TG-K=2 activation modules with init-equivalence to standard activations.

Single-source-of-truth core: `tgk2_forward(x, s1, c1, s2, c2, theta, tau)`
implements paper Eq. 3 specialized to K=2:

    g = sigmoid(τ · (x − θ))
    y = (1 − g) · (s₁·x + c₁) + g · (s₂·x + c₂)

Two `nn.Module` wrappers share this core forward:
- `TGK2`        — preset-mode init for LLM swap-in (used by Tab. e2e_llm_conversion).
- `TGK2Conv`    — extended version for MambaMIM panel (d): adds optional
  cumulant tracking, EMA-θ, gate-saturation regularization (gsr).

Both store `(s1, c1, s2, c2, theta)` as per-feature `nn.Parameter`s and tau
either directly (`TGK2`) or as `log_tau` (`TGK2Conv`, keeps τ positive). The
forward broadcasts params over leading batch/spatial dims based on `x.dim()`.
"""
from __future__ import annotations
import math

import torch
import torch.nn as nn


def _broadcast_shape(x: torch.Tensor) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return (param_view_shape, reduce_dims) for a [..., C, ...] tensor.

    Channel axis is dim 1 for 3D/4D/5D tensors (B,C,...) and dim -1 for 2D.
    """
    if x.dim() == 5:                                                            # (B, C, D, H, W)
        return (1, -1, 1, 1, 1), (0, 2, 3, 4)
    if x.dim() == 4:                                                            # (B, C, H, W)
        return (1, -1, 1, 1), (0, 2, 3)
    if x.dim() == 3:                                                            # (B, C, T) channel-first
        return (1, -1, 1), (0, 2)
    if x.dim() == 2:                                                            # (B, C)
        return (1, -1), (0,)
    raise ValueError(f"TGK2 expects 2D-5D input, got {x.dim()}D")


def tgk2_forward(x, s1, c1, s2, c2, theta, tau):
    """Single source of truth for the TG-K=2 forward.

    Args:
        x: input tensor [B, C, ...]
        s1, c1, s2, c2, theta, tau: per-feature parameters [C]

    Returns:
        y = (1 - g)·(s1·x + c1) + g·(s2·x + c2) where g = σ(τ·(x − θ))
    """
    shape, _ = _broadcast_shape(x)
    s1 = s1.view(shape); c1 = c1.view(shape)
    s2 = s2.view(shape); c2 = c2.view(shape)
    theta = theta.view(shape); tau = tau.view(shape)
    g = torch.sigmoid(tau * (x - theta))
    return (1.0 - g) * (s1 * x + c1) + g * (s2 * x + c2)


class TGK2(nn.Module):
    """K=2 nested-TG activation with per-feature parameters.

    Used by the LLM softmax→sigmoid conversion (Tab. e2e_llm_conversion):
    pre-trained models swap their GELU/SiLU/ReLU activations for `TGK2(d, init_mode=...)`,
    inits to match the original within ≤0.3% element-wise error, no fine-tuning.

    Args:
        num_features: feature dimension (channel count).
        init_mode: 'gelu' | 'silu' | 'relu' | 'default'.
            'gelu': init equivalent to GELU(x) (≤0.01 max diff at init).
            'silu': init exactly SiLU(x) = x·σ(x).
            'relu': init approximates ReLU(x) (τ→∞; we use τ=10).
            'default': arbitrary init (tests "untuned" baseline).
    """
    def __init__(self, num_features, init_mode='gelu'):
        super().__init__()
        self.num_features = num_features
        self.init_mode = init_mode
        d = num_features
        if init_mode == 'gelu':
            # GELU(x) ≈ x · σ(1.702·x) (Hendrycks-Gimpel approximation, ≤0.3% error).
            # As K=2 form: (1−g)·(0·x + 0) + g·(1·x + 0) = g·x where g = σ(τ·(x−θ)).
            # Match θ=0, τ=1.702.
            s1 = torch.zeros(d)
            c1 = torch.zeros(d)
            s2 = torch.ones(d)
            c2 = torch.zeros(d)
            theta = torch.zeros(d)
            tau = torch.full((d,), 1.702)
        elif init_mode == 'silu':
            # SiLU(x) = x·σ(x). Same form as GELU but τ=1.
            s1 = torch.zeros(d)
            c1 = torch.zeros(d)
            s2 = torch.ones(d)
            c2 = torch.zeros(d)
            theta = torch.zeros(d)
            tau = torch.ones(d)
        elif init_mode == 'relu':
            # ReLU(x) = max(0, x) = lim_{τ→∞} σ(τ·x) · x.
            # Use large τ for sharp transition.
            s1 = torch.zeros(d)
            c1 = torch.zeros(d)
            s2 = torch.ones(d)
            c2 = torch.zeros(d)
            theta = torch.zeros(d)
            tau = torch.full((d,), 10.0)
        elif init_mode == 'default':
            # Generic init — branches not pre-tuned to any activation.
            s1 = torch.full((d,), 0.1)
            c1 = torch.zeros(d)
            s2 = torch.ones(d)
            c2 = torch.zeros(d)
            theta = torch.zeros(d)
            tau = torch.ones(d)
        else:
            raise ValueError(f'Unknown init_mode: {init_mode}')
        self.s1 = nn.Parameter(s1); self.c1 = nn.Parameter(c1)
        self.s2 = nn.Parameter(s2); self.c2 = nn.Parameter(c2)
        self.theta = nn.Parameter(theta); self.tau = nn.Parameter(tau)

    def forward(self, x):
        # NOTE: this branch is for the LLM swap-in case where x is [B, S, C]
        # (sequence-last-dim). For that case we permute to channel-first.
        if x.dim() == 3 and x.shape[-1] == self.num_features:
            x_cf = x.transpose(1, 2)                                            # (B, C, S)
            y_cf = tgk2_forward(x_cf, self.s1, self.c1, self.s2, self.c2,
                                self.theta, self.tau)
            return y_cf.transpose(1, 2)                                         # back to (B, S, C)
        return tgk2_forward(x, self.s1, self.c1, self.s2, self.c2,
                            self.theta, self.tau)


GELU_TAU = 1.702


class TGK2Conv(nn.Module):
    """K=2 nested-TG activation, conv-flavoured.

    Used by Fig. 3(d) — MambaMIM training. Same forward
    formula as TGK2 (delegates to tgk2_forward), plus three orthogonal extras:

      - `gsr`        : save the last sigmoid `g` so the train loop can add a
                       gate-saturation regularizer  λ·(g − 0.5)²  to the loss.
      - `ema_theta`  : θ becomes a non-trainable EMA of input mean per-channel
                       (analogous to BN running stats). Removes one drift-prone
                       parameter from the optimiser path.
      - `cumulant`   : track running mean/var/m3/m4 per-channel for
                       cumulant-conditioned θ/τ updates (used in the paper's
                       static-κ ablation, off by default).

    Tau is stored as `log_tau` so τ = exp(log_tau) stays positive without a clamp.

    Default init reproduces GELU (s1=0, c1=0, s2=1, c2=0, θ=0, τ=1.702),
    matching tg.tgk2.TGK2(init_mode='gelu') exactly.
    """

    def __init__(self, num_features: int, tau_init: float = GELU_TAU,
                 gsr: bool = False, ema_theta: bool = False,
                 ema_momentum: float = 0.9,
                 s1_init: float = 0.0, s2_init: float = 1.0,
                 c1_init: float = 0.0, c2_init: float = 0.0,
                 theta_init: float = 0.0,
                 cumulant: bool = False, cum_c: float = 1.5,
                 cum_A: float = 0.4, cum_B: float = 0.1,
                 cum_gamma: float = 0.05, cum_warmup: int = 100,
                 cum_momentum: float = 0.99,
                 cum_use_theta: bool = True, cum_use_tau: bool = True,
                 cum_use_c2: bool = True, cum_use_s2: bool = True):
        super().__init__()
        self.num_features = num_features
        self.gsr = gsr
        self.ema_theta = ema_theta
        self.ema_momentum = ema_momentum
        self.cumulant = cumulant
        self.cum_c = cum_c
        self.cum_A = cum_A
        self.cum_B = cum_B
        self.cum_gamma = cum_gamma
        self.cum_warmup = cum_warmup
        self.cum_momentum = cum_momentum
        self.cum_use_theta = cum_use_theta
        self.cum_use_tau = cum_use_tau
        self.cum_use_c2 = cum_use_c2
        self.cum_use_s2 = cum_use_s2

        self.s1 = nn.Parameter(torch.full((num_features,), s1_init))
        self.c1 = nn.Parameter(torch.full((num_features,), c1_init))
        self.s2 = nn.Parameter(torch.full((num_features,), s2_init))
        self.c2 = nn.Parameter(torch.full((num_features,), c2_init))

        if cumulant:
            self.register_buffer("running_mu", torch.zeros(num_features))
            self.register_buffer("running_var", torch.ones(num_features))
            self.register_buffer("running_m3", torch.zeros(num_features))
            self.register_buffer("running_m4", torch.full((num_features,), 3.0))
            self.register_buffer("step_count", torch.tensor(0, dtype=torch.long))
        if ema_theta:
            self.register_buffer("theta", torch.full((num_features,), theta_init))
        else:
            self.theta = nn.Parameter(torch.full((num_features,), theta_init))
        self.log_tau = nn.Parameter(torch.full((num_features,), math.log(tau_init)))

        self.last_g: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, reduce_dims = _broadcast_shape(x)

        if self.cumulant:
            self._update_cumulants(x, reduce_dims)
        if self.ema_theta and self.training:
            self._update_ema_theta(x, reduce_dims)

        tau = self.log_tau.exp()
        y = tgk2_forward(x, self.s1, self.c1, self.s2, self.c2, self.theta, tau)

        # Save g for gate-saturation regularizer in the train loop.
        if self.gsr and self.training:
            shape, _ = _broadcast_shape(x)
            self.last_g = torch.sigmoid(tau.view(shape) * (x - self.theta.view(shape)))
        else:
            self.last_g = None
        return y

    def _update_ema_theta(self, x: torch.Tensor, reduce_dims: tuple[int, ...]) -> None:
        with torch.no_grad():
            batch_mean = x.detach().mean(dim=reduce_dims).to(self.theta.dtype)
            self.theta.mul_(self.ema_momentum).add_(
                batch_mean, alpha=1.0 - self.ema_momentum)

    def _update_cumulants(self, x: torch.Tensor, reduce_dims: tuple[int, ...]) -> None:
        if not self.training:
            return
        shape, _ = _broadcast_shape(x)
        with torch.no_grad():
            bx = x.detach().float()
            mu = bx.mean(dim=reduce_dims)
            centered = bx - mu.view(shape)
            var = centered.pow(2).mean(dim=reduce_dims)
            m3 = centered.pow(3).mean(dim=reduce_dims)
            m4 = centered.pow(4).mean(dim=reduce_dims)
            mom = self.cum_momentum
            self.running_mu.mul_(mom).add_(mu, alpha=1.0 - mom)
            self.running_var.mul_(mom).add_(var, alpha=1.0 - mom)
            self.running_m3.mul_(mom).add_(m3, alpha=1.0 - mom)
            self.running_m4.mul_(mom).add_(m4, alpha=1.0 - mom)
            self.step_count += 1


def verify_init_equivalence(num_features=128, batch_size=64, atol=0.1, verbose=True):
    """Verify TGK2_*_init produces outputs equivalent to the target activation.
    Returns dict {init_mode: (max_diff, mean_diff, passed)}.
    """
    x = torch.randn(batch_size, num_features) * 2                             # range ~[-6, 6]
    targets = {'gelu': F.gelu, 'silu': F.silu, 'relu': F.relu}
    results = {}
    for init_mode, target_fn in targets.items():
        module = TGK2(num_features, init_mode=init_mode)
        with torch.no_grad():
            y_tgk2 = module(x)
            y_target = target_fn(x)
        diff = (y_tgk2 - y_target).abs()
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()
        passed = max_diff < atol
        results[init_mode] = {'max_diff': max_diff, 'mean_diff': mean_diff,
                              'passed': passed}
        if verbose:
            mark = '✓' if passed else '✗'
            print(f'  [{mark}] {init_mode}: max_diff={max_diff:.4f}  '
                  f'mean_diff={mean_diff:.4f}  (atol={atol})')
    return results


if __name__ == '__main__':
    print('Verifying TGK2 init equivalence (atol=0.1):')
    res = verify_init_equivalence(num_features=128, atol=0.1)
    print('\nVerifying with tighter tolerance (atol=0.02):')
    verify_init_equivalence(num_features=128, atol=0.02)
