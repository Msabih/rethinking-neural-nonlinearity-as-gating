"""
tg — Single source of truth for the Threshold Gating (TG) primitive used in
"Rethinking Neural Nonlinearity as Gating" (NeurIPS 2026).

The TG primitive (paper Eq. 3):
    y_i = sum_{k=1..K} g_k(x_i) * (s_k * x_i + c_k)

with sigmoid gates g_k(x; tau, theta) = sigmoid(tau * (x - theta)).

Submodules:
- gating:          GatingModule, compute_gates_k2/k3/general
- linear:          KBranchLinear (K-branch linear with per-element gating)
- conv2d:          KBranchConv2d (K-branch conv2d via grouped conv)
- conv2d_fused:    KBranchConv2dFused (single-GEMM variant)
- per_connection:  PerConnectionLinear, ChannelGatingLinear, ...
- activation:      TGLActivation (trainable activation wrapper over TSL preset table)
- rnn:             TGLSigmoid, TGLTanh (drop-in RNN gate replacements)
- tgk2:            TGK2 with init-equivalence presets for GELU/SiLU/ReLU
- tsl_core:        activation -> TG parameter decomposition table
- softmax:         softmax as TG, sigmoid(z_i - LSE(z_{-i})) (Eq. 11)
"""

# Gating primitives
from .gating import GatingModule, compute_gates_k2, compute_gates_k3, compute_gates_general

# Layer implementations
from .linear import KBranchLinear, count_kbranch_params
from .conv2d import KBranchConv2d
from .conv2d_fused import KBranchConv2dFused

# Per-connection variants
from .per_connection import (
    PerConnectionLinear,
    ChannelGatingLinear,
    UntiedPerConnectionConv2d,
    PerConnectionConv2d,
)

# Activation wrapper
from .activation import TGLActivation, count_tgl_params

# RNN gate replacements
from .rnn import TGLSigmoid, TGLTanh

# TG-K=2 with init-equivalence (used by LLM exact-conversion + MambaMIM panel d)
from .tgk2 import TGK2, TGK2Conv, tgk2_forward
from .softmax import lse_theta_softmax, patch_softmax

__all__ = [
    'GatingModule', 'compute_gates_k2', 'compute_gates_k3', 'compute_gates_general',
    'KBranchLinear', 'count_kbranch_params',
    'KBranchConv2d',
    'KBranchConv2dFused',
    'PerConnectionLinear', 'ChannelGatingLinear',
    'UntiedPerConnectionConv2d', 'PerConnectionConv2d',
    'TGLActivation', 'count_tgl_params',
    'TGLSigmoid', 'TGLTanh',
    'TGK2', 'TGK2Conv', 'tgk2_forward',
    'lse_theta_softmax', 'patch_softmax',
]
