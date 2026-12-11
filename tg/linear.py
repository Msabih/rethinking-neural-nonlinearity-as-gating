"""
KBranchLinear - K-branch linear layer implementing true TGL equation.

This implements the correct TGL formulation with K separate weight matrices
and per-element gating:

    y_j = Sigma_i Sigma_k [ g_k(x_i) * W_k[j,i] * x_i ]

Where:
- g_k(x_i) = soft gate for input element i, branch k
- W_k = K separate weight matrices [out_features, in_features]
- Per-element gating: each x_i gets its own gate value based on its value

This is different from TGLActivation which only has scalar scales/offsets.
KBranchLinear has K full weight matrices, so params scale with K.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# Try to import Triton kernels for fast per-weight path
try:
    from kernels.triton import TGLPerWeightFunction, HAS_TRITON
except ImportError:
    HAS_TRITON = False


class KBranchLinear(nn.Module):
    """
    K-branch linear layer implementing true TGL equation with per-element gating.

    Instead of: y = W @ x + b  (standard linear)
    Computes:   y = Sigma_k [ W_k @ (g_k(x) * x) ] + b

    Where g_k(x) are per-element soft gates based on thresholds.

    Args:
        in_features: Input dimension
        out_features: Output dimension
        K: Number of branches (2 for ReLU-like, 3+ for more regions)
        tau_init: Initial temperature/sharpness for soft gating
        trainable_theta: Whether thresholds are learnable
        trainable_tau: Whether temperature is learnable

    Parameter count:
        - K weight matrices: K * out_features * in_features
        - 1 bias: out_features
        - K-1 thresholds (if trainable)
        - 1 log_tau (if trainable)

        Total: K * out * in + out + K (approx)
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        K: int = 2,
        tau_init: float = 1.0,
        trainable_theta: bool = True,
        trainable_tau: bool = True,
        per_connection: bool = False,  # per-connection theta,tau
        per_weight: bool = False,  # per-weight theta,tau (KAN-like)
    ):
        super().__init__()
        self.K = K
        self.in_features = in_features
        self.out_features = out_features
        self.per_connection = per_connection
        self.per_weight = per_weight

        # K separate weight matrices
        self.weights = nn.ParameterList([
            nn.Parameter(torch.empty(out_features, in_features))
            for _ in range(K)
        ])

        # Single shared bias
        self.bias = nn.Parameter(torch.zeros(out_features))

        # Gating parameters: theta and tau
        if per_weight:
            theta_shape = (K - 1, out_features, in_features)
            tau_shape = (out_features, in_features)
        elif per_connection:
            theta_shape = (K - 1, in_features)
            tau_shape = (in_features,)
        else:
            theta_shape = (K - 1,)
            tau_shape = ()

        if trainable_theta:
            self.theta = nn.Parameter(torch.zeros(*theta_shape))
        else:
            self.register_buffer('theta', torch.zeros(*theta_shape))

        if trainable_tau:
            self.log_tau = nn.Parameter(torch.full(tau_shape, math.log(tau_init)))
        else:
            self.register_buffer('log_tau', torch.full(tau_shape, math.log(tau_init)))

        # Store trainability flags
        self._trainable_theta = trainable_theta
        self._trainable_tau = trainable_tau

        # Initialize weights (Kaiming uniform, like nn.Linear)
        for k in range(K):
            nn.init.kaiming_uniform_(self.weights[k], a=math.sqrt(5))

        # Initialize bias (like nn.Linear)
        fan_in = in_features
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)

        # Initialize thresholds for ReLU-like behavior
        if K == 2:
            with torch.no_grad():
                self.theta.fill_(0.0)
        elif K == 3:
            with torch.no_grad():
                self.theta[0] = -1.0
                self.theta[1] = 1.0
        elif K >= 4:
            with torch.no_grad():
                for i in range(K - 1):
                    self.theta[i] = -1.0 + 2.0 * (i + 1) / K

    @property
    def tau(self) -> torch.Tensor:
        """Get current temperature value"""
        return self.log_tau.exp()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with per-element gating.

        Args:
            x: Input tensor [..., in_features]

        Returns:
            Output tensor [..., out_features]
        """
        if self.per_weight:
            return self._forward_per_weight(x)

        tau = self.tau

        # Compute per-element gates: g_k(x_i) for each input element
        # gates shape: [..., in_features, K]
        gates = self._compute_gates(x, tau)

        # For each branch k, compute gated input then matmul
        # y = Sigma_k W_k @ (g_k * x)
        output = torch.zeros(
            *x.shape[:-1], self.out_features,
            device=x.device, dtype=x.dtype
        )

        for k in range(self.K):
            gated_x = gates[..., k] * x  # [..., in_features]
            y_k = F.linear(gated_x, self.weights[k])  # [..., out_features]
            output = output + y_k

        output = output + self.bias

        return output

    def _forward_per_weight(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with per-weight gating (KAN-like).

        Uses Triton kernel when available (K=2, CUDA) for ~11x speedup and ~94% less memory.
        Falls back to PyTorch einsum otherwise.
        """
        # Fast path: Triton kernel for K=2 on CUDA
        if self.K == 2 and HAS_TRITON and x.is_cuda:
            leading_shape = x.shape[:-1]
            x_flat = x.reshape(-1, self.in_features)

            W1 = self.weights[1]  # branch for x > theta (gate=1)
            W2 = self.weights[0]  # branch for x < theta (gate=0)
            theta = self.theta[0]  # [O, I]
            tau = self.tau         # [O, I]

            y_flat = TGLPerWeightFunction.apply(x_flat, W1, W2, theta, tau)
            output = y_flat.reshape(*leading_shape, self.out_features)
            return output + self.bias

        # Fallback: PyTorch einsum
        gates = self._compute_gates_per_weight(x)

        x_4d = x.unsqueeze(-2).unsqueeze(-1)  # [..., 1, in, 1]

        gated_x = gates * x_4d

        W = torch.stack(list(self.weights), dim=0)

        output = torch.einsum('koi,...oik->...o', W, gated_x)

        return output + self.bias

    def _compute_gates_per_weight(self, x: torch.Tensor) -> torch.Tensor:
        """Compute per-weight gates (KAN-like)."""
        tau = self.tau
        x_expanded = x.unsqueeze(-2)

        if self.K == 2:
            g1 = torch.sigmoid(tau * (x_expanded - self.theta[0]))
            g0 = 1.0 - g1
            return torch.stack([g0, g1], dim=-1)
        else:
            gates = []
            gates.append(torch.sigmoid(tau * (self.theta[0] - x_expanded)))
            for i in range(self.K - 2):
                left = torch.sigmoid(tau * (x_expanded - self.theta[i]))
                right = torch.sigmoid(tau * (self.theta[i + 1] - x_expanded))
                gates.append(left * right)
            gates.append(torch.sigmoid(tau * (x_expanded - self.theta[-1])))

            gates = torch.stack(gates, dim=-1)
            gates = gates / (gates.sum(dim=-1, keepdim=True) + 1e-7)
            return gates

    def _compute_gates(self, x: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """Compute per-element soft gates."""
        if self.K == 2:
            if self.per_connection:
                g1 = torch.sigmoid(tau * (x - self.theta[0]))
            else:
                g1 = torch.sigmoid(tau * (x - self.theta[0]))
            g0 = 1.0 - g1
            return torch.stack([g0, g1], dim=-1)

        else:
            gates = []

            if self.per_connection:
                gates.append(torch.sigmoid(tau * (self.theta[0] - x)))
                for i in range(self.K - 2):
                    left = torch.sigmoid(tau * (x - self.theta[i]))
                    right = torch.sigmoid(tau * (self.theta[i + 1] - x))
                    gates.append(left * right)
                gates.append(torch.sigmoid(tau * (x - self.theta[-1])))
            else:
                gates.append(torch.sigmoid(tau * (self.theta[0] - x)))
                for i in range(self.K - 2):
                    left = torch.sigmoid(tau * (x - self.theta[i]))
                    right = torch.sigmoid(tau * (self.theta[i + 1] - x))
                    gates.append(left * right)
                gates.append(torch.sigmoid(tau * (x - self.theta[-1])))

            gates = torch.stack(gates, dim=-1)
            gates = gates / (gates.sum(dim=-1, keepdim=True) + 1e-7)

            return gates

    def extra_repr(self) -> str:
        mode = "per_weight" if self.per_weight else ("per_conn" if self.per_connection else "module")
        tau_str = f"tau_shape={self.tau.shape}" if self.per_weight else f"tau={self.tau.item():.2f}"
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"K={self.K}, mode={mode}, {tau_str}, "
            f"theta_train={self._trainable_theta}, tau_train={self._trainable_tau}"
        )


def count_kbranch_params(module: KBranchLinear) -> dict:
    """Count parameters in a KBranchLinear module"""
    weight_params = sum(w.numel() for w in module.weights)
    bias_params = module.bias.numel()
    theta_params = module.theta.numel() if isinstance(module.theta, nn.Parameter) else 0
    tau_params = 1 if isinstance(module.log_tau, nn.Parameter) else 0

    return {
        'weight_params': weight_params,
        'bias_params': bias_params,
        'theta_params': theta_params,
        'tau_params': tau_params,
        'total': weight_params + bias_params + theta_params + tau_params,
        'expected': module.K * module.out_features * module.in_features + module.out_features + (module.K - 1) + 1,
    }
