"""
TGL Gating Functions - Shared across all TGL layer types.

The gating mechanism is the core of TGL:
- K regions defined by K-1 thresholds
- Soft gates via sigmoid for differentiability
- Per-element or per-module granularity
"""

import math
import torch
import torch.nn as nn


def compute_gates_k2(x: torch.Tensor, theta: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """
    Compute gates for K=2 (ReLU-like, single threshold).

    Args:
        x: Input tensor [..., features]
        theta: Threshold, scalar or [features] for per-connection
        tau: Temperature, scalar or [features] for per-connection

    Returns:
        Gates tensor [..., features, 2] where gates[..., 0] + gates[..., 1] = 1
    """
    # g1 = σ(τ(x - θ)) for x > θ region
    # g0 = 1 - g1 for x < θ region
    g1 = torch.sigmoid(tau * (x - theta))
    g0 = 1.0 - g1
    return torch.stack([g0, g1], dim=-1)


def compute_gates_k3(x: torch.Tensor, theta: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """
    Compute gates for K=3 (hardtanh-like, two thresholds).

    Args:
        x: Input tensor [..., features]
        theta: Thresholds [2] or [2, features] for per-connection
        tau: Temperature, scalar or [features]

    Returns:
        Gates tensor [..., features, 3]
    """
    # Region 0: x < θ_0
    # Region 1: θ_0 < x < θ_1
    # Region 2: x > θ_1

    g0 = torch.sigmoid(tau * (theta[0] - x))
    g2 = torch.sigmoid(tau * (x - theta[1]))
    g1 = 1.0 - g0 - g2
    g1 = torch.clamp(g1, min=0)  # Numerical stability

    gates = torch.stack([g0, g1, g2], dim=-1)
    # Normalize to sum to 1
    gates = gates / (gates.sum(dim=-1, keepdim=True) + 1e-7)
    return gates


def compute_gates_general(x: torch.Tensor, theta: torch.Tensor, tau: torch.Tensor, K: int) -> torch.Tensor:
    """
    Compute gates for general K (K-1 thresholds).

    Args:
        x: Input tensor [..., features]
        theta: Thresholds [K-1] or [K-1, features] for per-connection
        tau: Temperature, scalar or [features]
        K: Number of branches

    Returns:
        Gates tensor [..., features, K]
    """
    if K == 2:
        return compute_gates_k2(x, theta[0] if theta.dim() > 0 else theta, tau)
    if K == 3:
        return compute_gates_k3(x, theta, tau)

    # General case: K regions with K-1 thresholds
    gates = []

    # First region: x < θ_0
    gates.append(torch.sigmoid(tau * (theta[0] - x)))

    # Middle regions: θ_{i-1} < x < θ_i
    for i in range(K - 2):
        left = torch.sigmoid(tau * (x - theta[i]))
        right = torch.sigmoid(tau * (theta[i + 1] - x))
        gates.append(left * right)

    # Last region: x > θ_{K-2}
    gates.append(torch.sigmoid(tau * (x - theta[-1])))

    gates = torch.stack(gates, dim=-1)
    # Normalize
    gates = gates / (gates.sum(dim=-1, keepdim=True) + 1e-7)
    return gates


class GatingModule(nn.Module):
    """
    Encapsulates gating parameters (θ, τ) and computation.

    Can be shared across layer types (Linear, Conv2d, etc.)

    Gating modes:
    - Module-level: θ, τ are scalars (shared across all features)
    - Per-connection: θ, τ per input feature [in_features]
    - Per-weight: θ, τ per weight [out_features, in_features] (KAN-like)
    """

    def __init__(
        self,
        K: int,
        num_features: int,
        per_connection: bool = False,
        per_weight: bool = False,
        out_features: int = None,
        trainable_theta: bool = True,
        trainable_tau: bool = True,
        tau_init: float = 1.0,
    ):
        super().__init__()
        self.K = K
        self.num_features = num_features
        self.per_connection = per_connection
        self.per_weight = per_weight
        self.out_features = out_features

        # Determine shapes
        if per_weight:
            assert out_features is not None, "out_features required for per_weight"
            theta_shape = (K - 1, out_features, num_features)
            tau_shape = (out_features, num_features)
        elif per_connection:
            theta_shape = (K - 1, num_features)
            tau_shape = (num_features,)
        else:
            theta_shape = (K - 1,)
            tau_shape = ()

        # Thresholds
        if trainable_theta:
            self.theta = nn.Parameter(torch.zeros(*theta_shape))
        else:
            self.register_buffer('theta', torch.zeros(*theta_shape))

        # Temperature (stored as log for positivity)
        if trainable_tau:
            self.log_tau = nn.Parameter(torch.full(tau_shape, math.log(tau_init)))
        else:
            self.register_buffer('log_tau', torch.full(tau_shape, math.log(tau_init)))

        self._trainable_theta = trainable_theta
        self._trainable_tau = trainable_tau

        # Initialize thresholds for ReLU-like behavior
        self._init_thresholds()

    def _init_thresholds(self):
        """Initialize thresholds for standard activation equivalence."""
        with torch.no_grad():
            if self.K == 2:
                self.theta.fill_(0.0)  # ReLU: threshold at 0
            elif self.K == 3:
                self.theta[0].fill_(-1.0)  # Hardtanh-like
                self.theta[1].fill_(1.0)
            else:
                # Evenly spaced in [-1, 1]
                for i in range(self.K - 1):
                    val = -1.0 + 2.0 * (i + 1) / self.K
                    if self.per_connection:
                        self.theta[i].fill_(val)
                    else:
                        self.theta[i] = val

    @property
    def tau(self) -> torch.Tensor:
        return self.log_tau.exp()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute gates for input x.

        Args:
            x: Input tensor [..., num_features]

        Returns:
            - Module/per-connection: Gates tensor [..., num_features, K]
            - Per-weight: Gates tensor [..., out_features, num_features, K]
        """
        if self.per_weight:
            return self._compute_gates_per_weight(x)
        return compute_gates_general(x, self.theta, self.tau, self.K)

    def _compute_gates_per_weight(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute per-weight gates (KAN-like).

        Args:
            x: Input tensor [..., in_features]

        Returns:
            Gates tensor [..., out_features, in_features, K]
        """
        # x: [..., in] -> [..., 1, in] for broadcasting with [out, in]
        x_expanded = x.unsqueeze(-2)  # [..., 1, in_features]

        if self.K == 2:
            # theta: [1, out, in], tau: [out, in]
            # g1 = σ(τ * (x - θ))
            g1 = torch.sigmoid(self.tau * (x_expanded - self.theta[0]))  # [..., out, in]
            g0 = 1.0 - g1
            return torch.stack([g0, g1], dim=-1)  # [..., out, in, 2]
        else:
            # General K case
            gates = []
            # First region: x < θ_0
            gates.append(torch.sigmoid(self.tau * (self.theta[0] - x_expanded)))
            # Middle regions
            for i in range(self.K - 2):
                left = torch.sigmoid(self.tau * (x_expanded - self.theta[i]))
                right = torch.sigmoid(self.tau * (self.theta[i + 1] - x_expanded))
                gates.append(left * right)
            # Last region: x > θ_{K-2}
            gates.append(torch.sigmoid(self.tau * (x_expanded - self.theta[-1])))

            gates = torch.stack(gates, dim=-1)
            gates = gates / (gates.sum(dim=-1, keepdim=True) + 1e-7)
            return gates

    def set_equivalence_params(self, theta_val: float = 0.0, tau_val: float = 100.0):
        """Set parameters for exact activation equivalence."""
        with torch.no_grad():
            self.theta.fill_(theta_val)
            self.log_tau.fill_(math.log(tau_val))

    def extra_repr(self) -> str:
        mode = "per_weight" if self.per_weight else ("per_conn" if self.per_connection else "module")
        out_str = f", out={self.out_features}" if self.per_weight else ""
        return (
            f"K={self.K}, in={self.num_features}{out_str}, "
            f"mode={mode}, "
            f"θ_train={self._trainable_theta}, τ_train={self._trainable_tau}"
        )
