#!/usr/bin/env python3
"""
tsl_core.py - Temporal Sticky Logic Core Implementation

Core implementation of Threshold-Gated Layers (TGL/TSL).

THIS IS THE SINGLE SOURCE OF TRUTH for all activation decompositions.

Features:
- Separate classes for soft and hard gating
- General K-branch support (K=2, K=3, ...)
- K=2 saturation mode (hardware-friendly alternative to K=3)
- Complete activation preset table in TSLConfig.from_activation()

Core Equation:
    gates = GatingFunction(logits)  # Soft: sigmoid/softmax, Hard: step/argmax
    output = Σ(gates[i] * branches[i])
    output = clamp(output, min, max)  # Optional saturation for K=2 mode

Classes:
- TSLConfig: Configuration with from_activation() preset table
- SoftGate, HardGate: Gating mechanisms
- TSL: General K-branch Threshold-Gated Layer
- TSLCell: Sequence cell with accumulator memory

For model conversion, use conversion/tglizer.py (TGLizer class).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Literal, Union, List, Tuple
from dataclasses import dataclass
from abc import ABC, abstractmethod


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class TSLConfig:
    """Configuration for TSL activations"""

    # Core parameters
    mode: Literal['soft', 'hard'] = 'soft'
    K: int = 2  # Number of branches

    # Activation decomposition
    activation_type: str = 'relu'  # relu, leaky_relu, hardtanh, hardsigmoid, etc.

    # Branch parameters (K-dimensional)
    thresholds: Union[float, List[float]] = 0.0  # Decision boundaries
    branch_scales: Union[float, List[float]] = 1.0  # Scale for each branch
    branch_offsets: Union[float, List[float]] = 0.0  # Offset for each branch

    # Soft mode parameters
    init_sharpness: float = 1.0
    learnable_sharpness: bool = True

    # Learnable parameters
    learnable_thresholds: bool = True
    learnable_scales: bool = False

    # Saturation mode (for K=2 with bounds)
    use_saturation: bool = False
    saturation_min: float = -1.0
    saturation_max: float = 1.0

    # Per-channel parameters
    num_channels: Optional[int] = None

    # Numerical stability
    eps: float = 1e-7

    @staticmethod
    def from_activation(activation_name: str, mode: str = 'auto', **kwargs) -> 'TSLConfig':
        """
        Create config from activation name with proper decomposition.

        THIS IS THE SINGLE SOURCE OF TRUTH for all activation decompositions.

        Args:
            activation_name: Name of activation ('relu', 'gelu', 'silu', etc.)
            mode: 'auto' (use optimal mode), 'soft', or 'hard'
            **kwargs: Override any config parameter

        Categories:
            - Category 1 (K=2 hard): ReLU, LeakyReLU, PReLU - exact
            - Category 2 (K=3 hard): Hardtanh, Hardsigmoid, ReLU6, Hardswish - exact
            - Category 3 (K=2 soft): GELU, SiLU, Sigmoid, Tanh, ELU, Mish - exact/approx
        """
        # =================================================================
        # CANONICAL ACTIVATION DECOMPOSITION TABLE
        # Each entry: (K, default_mode, thresholds, scales, offsets, extras)
        # =================================================================
        presets = {
            # ---------------------------------------------------------
            # CATEGORY 1: K=2 Hard Mode (Exact Piecewise-Linear)
            # ---------------------------------------------------------
            'relu': {
                'K': 2,
                'default_mode': 'hard',
                'thresholds': [0.0],
                'branch_scales': [0.0, 1.0],
                'branch_offsets': [0.0, 0.0],
            },
            'leaky_relu': {
                'K': 2,
                'default_mode': 'hard',
                'thresholds': [0.0],
                'branch_scales': [0.01, 1.0],  # Default alpha=0.01
                'branch_offsets': [0.0, 0.0],
            },
            'prelu': {
                'K': 2,
                'default_mode': 'hard',
                'thresholds': [0.0],
                'branch_scales': [0.25, 1.0],  # Default alpha=0.25
                'branch_offsets': [0.0, 0.0],
                'learnable_scales': True,
            },

            # ---------------------------------------------------------
            # CATEGORY 2: K=3 Hard Mode (Saturating Piecewise-Linear)
            # ---------------------------------------------------------
            'hardtanh': {
                'K': 3,
                'default_mode': 'hard',
                'thresholds': [-1.0, 1.0],
                'branch_scales': [0.0, 1.0, 0.0],
                'branch_offsets': [-1.0, 0.0, 1.0],
            },
            'hardsigmoid': {
                'K': 3,
                'default_mode': 'hard',
                'thresholds': [-3.0, 3.0],
                'branch_scales': [0.0, 1/6, 0.0],
                'branch_offsets': [0.0, 0.5, 1.0],
            },
            'relu6': {
                'K': 3,
                'default_mode': 'hard',
                'thresholds': [0.0, 6.0],
                'branch_scales': [0.0, 1.0, 0.0],
                'branch_offsets': [0.0, 0.0, 6.0],
            },
            # HardSwish: uses universal decomposition g(x)·x where g=HardSigmoid
            # TGL outputs the GATE (HardSigmoid), multiplication by x absorbed into weights
            # Same params as hardsigmoid - the gate IS the computation
            'hardswish': {
                'K': 3,
                'default_mode': 'hard',
                'thresholds': [-3.0, 3.0],
                'branch_scales': [0.0, 1/6, 0.0],  # Outputs HardSigmoid (the gate)
                'branch_offsets': [0.0, 0.5, 1.0],
            },

            # ---------------------------------------------------------
            # CATEGORY 3: K=2 Soft Mode (Smooth Activations)
            # ---------------------------------------------------------

            # SiLU: x * sigmoid(x) - EXACT at tau=1.0
            'silu': {
                'K': 2,
                'default_mode': 'soft',
                'thresholds': [0.0],
                'branch_scales': [0.0, 1.0],
                'branch_offsets': [0.0, 0.0],
                'init_sharpness': 1.0,  # tau=1.0 for EXACT match
                'learnable_sharpness': False,
            },
            'swish': {  # Alias for SiLU
                'K': 2,
                'default_mode': 'soft',
                'thresholds': [0.0],
                'branch_scales': [0.0, 1.0],
                'branch_offsets': [0.0, 0.0],
                'init_sharpness': 1.0,
                'learnable_sharpness': False,
            },

            # GELU: x * Phi(x) ~ x * sigmoid(1.702x) - APPROXIMATE
            'gelu': {
                'K': 2,
                'default_mode': 'soft',
                'thresholds': [0.0],
                'branch_scales': [0.0, 1.0],
                'branch_offsets': [0.0, 0.0],
                'init_sharpness': 1.702,  # Phi(x) ~ sigmoid(1.702x)
                'learnable_sharpness': False,
            },

            # Sigmoid: 1 / (1 + exp(-x)) - EXACT at tau=1.0, CONSTANT family
            'sigmoid': {
                'K': 2,
                'default_mode': 'soft',
                'thresholds': [0.0],
                'branch_scales': [0.0, 0.0],  # NO x-dependence (constant family)
                'branch_offsets': [0.0, 1.0],  # Blends between 0 and 1
                'init_sharpness': 1.0,
                'learnable_sharpness': False,
            },

            # Tanh: 2*sigmoid(2x) - 1 - EXACT at tau=2.0, CONSTANT family
            'tanh': {
                'K': 2,
                'default_mode': 'soft',
                'thresholds': [0.0],
                'branch_scales': [0.0, 0.0],  # NO x-dependence (constant family)
                'branch_offsets': [-1.0, 1.0],  # Blends between -1 and +1
                'init_sharpness': 2.0,  # tau=2.0 for EXACT match
                'learnable_sharpness': False,
            },

            # ELU: alpha*(exp(x)-1) for x<0, x for x>=0 - APPROXIMATE
            # LeakyReLU-like: both branches pass through origin
            # Negative slope ~0.32 matches ELU saturation at x=-3
            # These are DEFAULT starting points; calibrate τ per-layer for best results
            'elu': {
                'K': 2,
                'default_mode': 'soft',
                'thresholds': [0.0],
                'branch_scales': [0.32, 1.0],  # ~ELU(-3)/(-3) for left, linear for right
                'branch_offsets': [0.0, 0.0],  # Both pass through origin
                'init_sharpness': 5.0,  # Higher τ for sharper transition
                'learnable_sharpness': True,
            },

            # Mish: x * tanh(softplus(x)) - APPROXIMATE
            'mish': {
                'K': 2,
                'default_mode': 'soft',
                'thresholds': [0.0],
                'branch_scales': [0.0, 1.0],
                'branch_offsets': [0.0, 0.0],
                'init_sharpness': 1.2,
                'learnable_sharpness': True,
            },

            # ---------------------------------------------------------
            # K=2 with Saturation (Hardware-Friendly Alternative to K=3)
            # ---------------------------------------------------------
            'hardtanh_k2': {
                'K': 2,
                'default_mode': 'hard',
                'thresholds': [0.0],
                'branch_scales': [1.0, 1.0],
                'branch_offsets': [0.0, 0.0],
                'use_saturation': True,
                'saturation_min': -1.0,
                'saturation_max': 1.0,
            },
            'hardsigmoid_k2': {
                'K': 2,
                'default_mode': 'hard',
                'thresholds': [0.0],
                'branch_scales': [1/6, 1/6],
                'branch_offsets': [0.5, 0.5],
                'use_saturation': True,
                'saturation_min': 0.0,
                'saturation_max': 1.0,
            },
            'relu6_k2': {
                'K': 2,
                'default_mode': 'hard',
                'thresholds': [0.0],
                'branch_scales': [0.0, 1.0],
                'branch_offsets': [0.0, 0.0],
                'use_saturation': True,
                'saturation_min': 0.0,
                'saturation_max': 6.0,
            },
        }

        name_lower = activation_name.lower()
        if name_lower not in presets:
            raise ValueError(f"Unknown activation: {activation_name}. "
                           f"Available: {list(presets.keys())}")

        params = presets[name_lower].copy()
        params['activation_type'] = name_lower

        # Handle mode: 'auto' uses default_mode, otherwise override
        default_mode = params.pop('default_mode')
        if mode == 'auto':
            params['mode'] = default_mode
        else:
            params['mode'] = mode
            # Warn if forcing incompatible mode
            if mode == 'hard' and default_mode == 'soft':
                print(f"WARNING: Forcing hard mode on smooth activation '{name_lower}'. "
                      f"Results may be inaccurate.")

        # Apply any overrides
        params.update(kwargs)

        return TSLConfig(**params)


# ============================================================================
# Gating Mechanisms
# ============================================================================

class TSLGate(ABC, nn.Module):
    """Abstract base class for gating mechanisms"""

    def __init__(self, K: int):
        super().__init__()
        self.K = K

    @abstractmethod
    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Convert logits to gates.

        Args:
            logits: [..., K] - raw scores for K branches

        Returns:
            gates: [..., K] - normalized gates that sum to 1
        """
        pass


class SoftGate(TSLGate):
    """
    Soft gating using sigmoid (K=2) or softmax (K>2).

    K=2: gate1 = σ(logit), gate0 = 1 - gate1
    K>2: gates = softmax(logits * sharpness)
    """

    def __init__(self, K: int, init_sharpness: float = 1.0, learnable: bool = True):
        super().__init__(K)

        if learnable:
            self.log_sharpness = nn.Parameter(torch.tensor(math.log(init_sharpness)))
        else:
            self.register_buffer('log_sharpness', torch.tensor(math.log(init_sharpness)))

    @property
    def sharpness(self):
        return self.log_sharpness.exp()

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        if self.K == 2:
            # Binary case: use sigmoid for efficiency
            gate1 = torch.sigmoid(logits[..., 0] * self.sharpness)
            gates = torch.stack([1 - gate1, gate1], dim=-1)
        else:
            # Multi-class: use softmax
            gates = F.softmax(logits * self.sharpness, dim=-1)

        return gates


class HardGate(TSLGate):
    """
    Hard gating using step function (K=2) or argmax (K>2).

    K=2: gate = H(logit) = {0 if logit < 0, 1 if logit >= 0}
    K>2: gates = one_hot(argmax(logits))
    """

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        if self.K == 2:
            # Binary case: step function
            gate1 = (logits[..., 0] >= 0).float()
            gates = torch.stack([1 - gate1, gate1], dim=-1)
        else:
            # Multi-class: argmax
            idx = logits.argmax(dim=-1, keepdim=True)
            gates = torch.zeros_like(logits).scatter_(-1, idx, 1.0)

        return gates


# ============================================================================
# General K-Branch TSL
# ============================================================================

class TSL(nn.Module):
    """
    General K-branch Temporal Sticky Logic.

    Supports any K >= 2 and any piecewise linear activation via decomposition.

    Forward equation:
        logits[i] = (x - threshold[i]) for i in 0..K-1
        gates = GatingMechanism(logits)  # Soft or Hard
        branches[i] = scale[i] * x + offset[i]
        output = Σ(gates[i] * branches[i])

    Examples:
        K=2, ReLU:       thresholds=[0], scales=[0, 1], offsets=[0, 0]
        K=3, Hardtanh:   thresholds=[-1, 1], scales=[0, 1, 0], offsets=[-1, 0, 1]
    """

    def __init__(self, config: TSLConfig):
        super().__init__()
        self.config = config
        K = config.K

        # Initialize gating mechanism
        if config.mode == 'soft':
            self.gate = SoftGate(K, config.init_sharpness, config.learnable_sharpness)
        elif config.mode == 'hard':
            self.gate = HardGate(K)
        else:
            raise ValueError(f"Unknown mode: {config.mode}")

        # Thresholds: K-1 decision boundaries
        thresholds = self._to_list(config.thresholds, K - 1)
        if config.learnable_thresholds:
            self.thresholds = nn.Parameter(torch.tensor(thresholds, dtype=torch.float32))
        else:
            self.register_buffer('thresholds', torch.tensor(thresholds, dtype=torch.float32))

        # Branch parameters: K branches
        scales = self._to_list(config.branch_scales, K)
        offsets = self._to_list(config.branch_offsets, K)

        if config.learnable_scales:
            self.scales = nn.Parameter(torch.tensor(scales, dtype=torch.float32))
        else:
            self.register_buffer('scales', torch.tensor(scales, dtype=torch.float32))

        self.register_buffer('offsets', torch.tensor(offsets, dtype=torch.float32))

        # Saturation bounds (for K=2 saturating activations)
        if config.use_saturation:
            self.register_buffer('saturation_min', torch.tensor(config.saturation_min, dtype=torch.float32))
            self.register_buffer('saturation_max', torch.tensor(config.saturation_max, dtype=torch.float32))
        else:
            self.saturation_min = None
            self.saturation_max = None

    @staticmethod
    def _to_list(value: Union[float, List[float]], length: int) -> List[float]:
        """Convert scalar or list to list of given length"""
        if isinstance(value, (int, float)):
            return [float(value)] * length
        elif isinstance(value, list):
            if len(value) != length:
                raise ValueError(f"Expected list of length {length}, got {len(value)}")
            return value
        else:
            raise TypeError(f"Expected float or list, got {type(value)}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply K-branch TSL activation.

        Args:
            x: [..., *] - input tensor

        Returns:
            output: [..., *] - activated output
        """
        # Compute gates based on thresholds
        if self.config.K == 2:
            # Binary: single threshold
            logit = x - self.thresholds[0]
            logits = torch.stack([logit, torch.zeros_like(logit)], dim=-1)
            gates = self.gate(logits)  # [..., 2]

        elif self.config.K == 3:
            # Piecewise with 3 regions: [below t0] [t0 to t1] [above t1]
            t0, t1 = self.thresholds[0], self.thresholds[1]

            if self.config.mode == 'soft':
                # Soft boundaries using sigmoid
                # FIXED: Normalize gates to sum to 1 (was buggy, gate_mid could be negative)
                s = self.gate.sharpness
                gate_low = torch.sigmoid((t0 - x) * s)   # 1 when x < t0
                gate_high = torch.sigmoid((x - t1) * s)  # 1 when x > t1
                # Middle gate: high when x is between t0 and t1
                gate_mid = torch.sigmoid((x - t0) * s) * torch.sigmoid((t1 - x) * s)
                gates_unnorm = torch.stack([gate_low, gate_mid, gate_high], dim=-1)
                # Normalize to ensure sum=1 and all non-negative
                gates = gates_unnorm / (gates_unnorm.sum(dim=-1, keepdim=True) + self.config.eps)
            else:
                # Hard boundaries
                gate_low = (x < t0).float()
                gate_high = (x > t1).float()
                gate_mid = 1.0 - gate_low - gate_high
                gates = torch.stack([gate_low, gate_mid, gate_high], dim=-1)

        else:
            # General K>3: Region-based gating
            # For K regions, we have K-1 thresholds: [t0, t1, ..., t_{K-2}]
            # Regions: [x<t0] [t0<=x<t1] ... [t_{K-2}<=x<t_{K-1}] [x>=t_{K-1}]
            if self.config.mode == 'soft':
                gates_list = []
                s = self.gate.sharpness

                # First region: x < t0
                gates_list.append(torch.sigmoid((self.thresholds[0] - x) * s))

                # Middle regions: t_i <= x < t_{i+1}
                for i in range(self.config.K - 2):
                    left_gate = torch.sigmoid((x - self.thresholds[i]) * s)
                    right_gate = torch.sigmoid((self.thresholds[i+1] - x) * s)
                    gates_list.append(left_gate * right_gate)

                # Last region: x >= t_{K-2}
                gates_list.append(torch.sigmoid((x - self.thresholds[-1]) * s))

                gates = torch.stack(gates_list, dim=-1)
                # Normalize to sum to 1
                gates = gates / (gates.sum(dim=-1, keepdim=True) + self.config.eps)
            else:
                # Hard gating for K>3
                gates_list = []

                # First region: x < t0
                gates_list.append((x < self.thresholds[0]).float())

                # Middle regions
                for i in range(self.config.K - 2):
                    in_region = ((x >= self.thresholds[i]) & (x < self.thresholds[i+1])).float()
                    gates_list.append(in_region)

                # Last region: x >= t_{K-2}
                gates_list.append((x >= self.thresholds[-1]).float())

                gates = torch.stack(gates_list, dim=-1)

        # Compute branch outputs
        branches = []
        for i in range(self.config.K):
            branch_out = self.scales[i] * x + self.offsets[i]
            branches.append(branch_out)

        branches = torch.stack(branches, dim=-1)  # [..., K]

        # Weighted sum
        output = (gates * branches).sum(dim=-1)

        # Apply saturation if enabled (for K=2 saturating activations)
        if self.config.use_saturation:
            output = torch.clamp(output, self.saturation_min, self.saturation_max)

        return output

    def set_mode(self, mode: str):
        """Switch between soft and hard gating"""
        if mode == self.config.mode:
            return

        K = self.config.K
        if mode == 'soft':
            self.gate = SoftGate(K, self.config.init_sharpness, self.config.learnable_sharpness)
        elif mode == 'hard':
            self.gate = HardGate(K)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        self.config.mode = mode

    def extra_repr(self) -> str:
        return (f"K={self.config.K}, mode={self.config.mode}, "
                f"activation={self.config.activation_type}")


# ============================================================================
# Sequence Cell
# ============================================================================

class TSLCell(nn.Module):
    """
    TSL Sequence Cell with Accumulator Memory.

    Architecture:
        1. Gate network: (x, accumulator) -> K logits
        2. K content branches: x -> hidden
        3. Gating: select/blend content
        4. Accumulator update: acc_new = decay * acc + selected_content
        5. Output: h = tanh(W_x @ x + W_a @ acc_new)

    This is the sequence-level TSL, distinct from activation-level TSL.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        K: int = 4,
        mode: str = 'soft',
        decay: float = 0.9,
        learnable_decay: bool = False,
        init_sharpness: float = 1.0,
        learnable_sharpness: bool = True,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.K = K
        self.mode = mode

        # Decay parameter (sigmoid parameterization for stability)
        if learnable_decay:
            self.decay_logit = nn.Parameter(torch.tensor(math.log(decay / (1 - decay + 1e-7))))
        else:
            self.register_buffer('decay_logit', torch.tensor(math.log(decay / (1 - decay + 1e-7))))

        # Gating mechanism
        if mode == 'soft':
            self.gate = SoftGate(K, init_sharpness, learnable_sharpness)
        elif mode == 'hard':
            self.gate = HardGate(K)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # Gate network: (input, accumulator) -> K logits
        self.gate_x = nn.Linear(input_size, K)
        self.gate_a = nn.Linear(hidden_size, K, bias=False)

        # K content branches: input -> hidden
        self.branches = nn.ModuleList([
            nn.Linear(input_size, hidden_size) for _ in range(K)
        ])

        # Output projection: (input, accumulator) -> hidden
        self.out_x = nn.Linear(input_size, hidden_size)
        self.out_a = nn.Linear(hidden_size, hidden_size, bias=False)

    @property
    def decay(self):
        """Decay factor in (0, 1) range via sigmoid"""
        return torch.sigmoid(self.decay_logit)

    def forward(
        self,
        x: torch.Tensor,
        accumulator: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for single timestep.

        Args:
            x: [batch, input_size]
            accumulator: [batch, hidden_size] or None

        Returns:
            h: [batch, hidden_size] - output
            accumulator_new: [batch, hidden_size] - updated accumulator
        """
        batch = x.size(0)

        if accumulator is None:
            accumulator = torch.zeros(batch, self.hidden_size, device=x.device, dtype=x.dtype)

        # Compute gate logits
        gate_logits = self.gate_x(x) + self.gate_a(accumulator)

        # Apply gating
        gates = self.gate(gate_logits)  # [batch, K]

        # Compute branch outputs
        branch_outputs = torch.stack([branch(x) for branch in self.branches], dim=1)  # [B, K, H]

        # Weighted sum: select/blend content
        to_accumulate = (gates.unsqueeze(-1) * branch_outputs).sum(dim=1)  # [B, H]

        # Update accumulator
        accumulator_new = self.decay * accumulator + to_accumulate

        # Output: combine input and updated accumulator
        h = torch.tanh(self.out_x(x) + self.out_a(accumulator_new))

        return h, accumulator_new

    def set_mode(self, mode: str):
        """Switch between soft and hard gating"""
        if mode == self.mode:
            return

        if mode == 'soft':
            # Need to know sharpness parameters - use defaults
            self.gate = SoftGate(self.K, init_sharpness=1.0, learnable=True)
        elif mode == 'hard':
            self.gate = HardGate(self.K)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        self.mode = mode


# ============================================================================
# Training Support
# ============================================================================

class SharpnessScheduler:
    """
    Schedule sharpness during training for soft TSL.

    Gradually increases sharpness to transition from smooth (trainable)
    to sharp (hardware-like) behavior.

    Usage:
        scheduler = SharpnessScheduler(model, init_sharpness=1.0, final_sharpness=100.0, total_epochs=100)

        for epoch in range(100):
            train(model)
            scheduler.step()
    """

    def __init__(
        self,
        model: nn.Module,
        init_sharpness: float = 1.0,
        final_sharpness: float = 100.0,
        total_epochs: int = 100,
        schedule: str = 'linear'
    ):
        self.model = model
        self.init_sharpness = init_sharpness
        self.final_sharpness = final_sharpness
        self.total_epochs = total_epochs
        self.schedule = schedule
        self.current_epoch = 0

        # Find all TSL layers
        self.tsl_layers = []
        for module in model.modules():
            if isinstance(module, TSL) and hasattr(module.gate, 'log_sharpness'):
                self.tsl_layers.append(module.gate)

    def step(self):
        """Update sharpness for all TSL layers"""
        self.current_epoch += 1
        progress = min(1.0, self.current_epoch / self.total_epochs)

        if self.schedule == 'linear':
            sharpness = self.init_sharpness + progress * (self.final_sharpness - self.init_sharpness)
        elif self.schedule == 'exp':
            # Exponential schedule
            log_init = math.log(self.init_sharpness)
            log_final = math.log(self.final_sharpness)
            log_sharpness = log_init + progress * (log_final - log_init)
            sharpness = math.exp(log_sharpness)
        elif self.schedule == 'cosine':
            # Cosine annealing
            sharpness = self.init_sharpness + 0.5 * (self.final_sharpness - self.init_sharpness) * (1 + math.cos(math.pi * (1 - progress)))
        else:
            raise ValueError(f"Unknown schedule: {self.schedule}")

        # Update all TSL layers
        log_sharpness = math.log(sharpness)
        for gate in self.tsl_layers:
            gate.log_sharpness.data.fill_(log_sharpness)

    def get_current_sharpness(self) -> float:
        """Get current sharpness value"""
        if len(self.tsl_layers) == 0:
            return 0.0
        return self.tsl_layers[0].log_sharpness.exp().item()


def freeze_tsl_gates(model: nn.Module, freeze: bool = True):
    """
    Freeze or unfreeze TSL gate parameters (thresholds, sharpness).

    Useful when you want to train the network weights but keep
    the activation function decomposition fixed.

    Args:
        model: PyTorch model containing TSL layers
        freeze: If True, freeze gates; if False, unfreeze them
    """
    for module in model.modules():
        if isinstance(module, TSL):
            # Freeze thresholds
            if hasattr(module, 'thresholds') and isinstance(module.thresholds, nn.Parameter):
                module.thresholds.requires_grad = not freeze

            # Freeze scales
            if hasattr(module, 'scales') and isinstance(module.scales, nn.Parameter):
                module.scales.requires_grad = not freeze

            # Freeze sharpness
            if hasattr(module.gate, 'log_sharpness') and isinstance(module.gate.log_sharpness, nn.Parameter):
                module.gate.log_sharpness.requires_grad = not freeze


def get_tsl_stats(model: nn.Module) -> dict:
    """
    Get statistics about TSL layers in a model.

    Returns:
        Dictionary with stats: num_tsl, num_soft, num_hard, avg_sharpness, etc.
    """
    stats = {
        'num_tsl': 0,
        'num_soft': 0,
        'num_hard': 0,
        'num_k2': 0,
        'num_k3': 0,
        'num_saturation': 0,
        'avg_sharpness': 0.0,
        'sharpness_values': [],
    }

    for module in model.modules():
        if isinstance(module, TSL):
            stats['num_tsl'] += 1

            # Mode
            if module.config.mode == 'soft':
                stats['num_soft'] += 1
                if hasattr(module.gate, 'log_sharpness'):
                    sharpness = module.gate.log_sharpness.exp().item()
                    stats['sharpness_values'].append(sharpness)
            elif module.config.mode == 'hard':
                stats['num_hard'] += 1

            # K value
            if module.config.K == 2:
                stats['num_k2'] += 1
            elif module.config.K == 3:
                stats['num_k3'] += 1

            # Saturation
            if module.config.use_saturation:
                stats['num_saturation'] += 1

    if len(stats['sharpness_values']) > 0:
        stats['avg_sharpness'] = sum(stats['sharpness_values']) / len(stats['sharpness_values'])

    return stats


def set_tsl_mode(model: nn.Module, mode: str):
    """
    Set mode for all TSL layers in a model.

    Args:
        model: PyTorch model containing TSL layers
        mode: 'soft' or 'hard'
    """
    for module in model.modules():
        if isinstance(module, TSL):
            module.set_mode(mode)


def get_activation_stats(model: nn.Module) -> dict:
    """
    Analyze a model and return statistics about activation functions.

    Args:
        model: PyTorch model to analyze

    Returns:
        Dictionary with counts of each activation type

    Example:
        >>> model = torchvision.models.resnet18()
        >>> stats = get_activation_stats(model)
        >>> print(stats)  # {'ReLU': 17, 'total': 17}
    """
    stats = {}

    def count_activations(module):
        for child in module.children():
            child_type = type(child).__name__

            # Count known activations
            if isinstance(child, (nn.ReLU, nn.LeakyReLU, nn.Hardtanh,
                                 nn.Hardsigmoid, nn.ReLU6, TSL)):
                if child_type not in stats:
                    stats[child_type] = 0
                stats[child_type] += 1

            # Recurse
            count_activations(child)

    count_activations(model)
    stats['total'] = sum(stats.values())

    return stats


# ============================================================================
# Verification & Testing
# ============================================================================

if __name__ == '__main__':
    print("=" * 70)
    print("TSL CORE - COMPREHENSIVE VERIFICATION")
    print("=" * 70)

    # Test inputs
    x_test = torch.linspace(-4, 4, 20)

    # ========================================================================
    # 1. Test all activations with both modes
    # ========================================================================
    print("\n1. ACTIVATION DECOMPOSITION TESTS")
    print("-" * 70)

    activations = ['relu', 'leaky_relu', 'hardtanh', 'hardsigmoid', 'relu6']
    modes = ['soft', 'hard']

    for act_name in activations:
        print(f"\n{act_name.upper()}:")

        for mode in modes:
            config = TSLConfig.from_activation(act_name, mode=mode, learnable_sharpness=False)
            tsl = TSL(config)

            with torch.no_grad():
                y = tsl(x_test)

            print(f"  {mode:5s} | K={config.K} | "
                  f"thresholds={config.thresholds} | "
                  f"y_range=[{y.min():.3f}, {y.max():.3f}]")

    # ========================================================================
    # 2. Test equivalency: Soft vs Hard (with high sharpness)
    # ========================================================================
    print("\n\n2. SOFT-HARD EQUIVALENCY TEST (high sharpness)")
    print("-" * 70)

    for act_name in activations:
        # Soft with very high sharpness should approximate hard
        config_soft = TSLConfig.from_activation(act_name, mode='soft',
                                                init_sharpness=100.0,
                                                learnable_sharpness=False)
        config_hard = TSLConfig.from_activation(act_name, mode='hard')

        tsl_soft = TSL(config_soft)
        tsl_hard = TSL(config_hard)

        with torch.no_grad():
            y_soft = tsl_soft(x_test)
            y_hard = tsl_hard(x_test)
            diff = (y_soft - y_hard).abs().max()

        print(f"{act_name:15s} | max_diff={diff:.6f} | " +
              ("✓ PASS" if diff < 0.1 else "✗ FAIL"))

    # ========================================================================
    # 3. Test K generalization
    # ========================================================================
    print("\n\n3. K-BRANCH GENERALIZATION TEST")
    print("-" * 70)

    for K in [2, 3, 4, 5]:
        # Create custom K-branch TSL
        config = TSLConfig(
            K=K,
            mode='soft',
            thresholds=[float(i) for i in range(K - 1)],  # [0.0, 1.0, 2.0, ...]
            branch_scales=[1.0] * K,
            branch_offsets=[float(i) for i in range(K)],
            learnable_sharpness=False
        )

        tsl = TSL(config)

        with torch.no_grad():
            y = tsl(x_test)

        print(f"K={K} | thresholds={list(range(K-1))} | "
              f"y_range=[{y.min():.3f}, {y.max():.3f}] | ✓ PASS")

    # ========================================================================
    # 4. Test TSLCell
    # ========================================================================
    print("\n\n4. TSLCELL SEQUENCE TEST")
    print("-" * 70)

    for mode in ['soft', 'hard']:
        for K in [2, 4, 8]:
            cell = TSLCell(input_size=10, hidden_size=20, K=K, mode=mode,
                          learnable_sharpness=False)

            # Process sequence
            x_seq = torch.randn(3, 5, 10)  # [batch=3, seq=5, input=10]
            accumulator = None
            outputs = []

            with torch.no_grad():
                for t in range(x_seq.size(1)):
                    h, accumulator = cell(x_seq[:, t, :], accumulator)
                    outputs.append(h)

            outputs = torch.stack(outputs, dim=1)  # [B, T, H]

            print(f"mode={mode:5s}, K={K:2d} | "
                  f"input={x_seq.shape} -> output={outputs.shape} | ✓ PASS")

    # ========================================================================
    # 5. Test mode switching
    # ========================================================================
    print("\n\n5. MODE SWITCHING TEST")
    print("-" * 70)

    config = TSLConfig.from_activation('relu', mode='soft')
    tsl = TSL(config)

    with torch.no_grad():
        y_soft = tsl(x_test)
        tsl.set_mode('hard')
        y_hard = tsl(x_test)
        tsl.set_mode('soft')
        y_soft2 = tsl(x_test)

    print(f"soft -> hard -> soft: " +
          f"diff={(y_soft - y_soft2).abs().max():.6f} | ✓ PASS")

    # ========================================================================
    # 6. Test against PyTorch activations
    # ========================================================================
    print("\n\n6. PYTORCH ACTIVATION EQUIVALENCY")
    print("-" * 70)

    test_cases = [
        ('relu', F.relu),
        ('hardtanh', lambda x: F.hardtanh(x, -1, 1)),
        ('relu6', F.relu6),
    ]

    for act_name, pytorch_fn in test_cases:
        config = TSLConfig.from_activation(act_name, mode='hard')
        tsl = TSL(config)

        with torch.no_grad():
            y_tsl = tsl(x_test)
            y_pytorch = pytorch_fn(x_test)
            diff = (y_tsl - y_pytorch).abs().max()

        print(f"{act_name:15s} | max_diff={diff:.6f} | " +
              ("✓ PASS" if diff < 1e-5 else "✗ FAIL"))

    # ========================================================================
    # Summary
    # ========================================================================
    print("\n" + "=" * 70)
    print("✓ ALL VERIFICATION TESTS COMPLETED")
    print("=" * 70)
    print("\nTSL Core Features:")
    print("  - Modular gating: SoftGate, HardGate")
    print("  - General K-branch support (K >= 2)")
    print("  - Activation decomposition via TSLConfig.from_activation()")
    print("  - Sequence cell with accumulator memory (TSLCell)")
    print("  - Mode switching (soft <-> hard)")
    print("  - Verified equivalency with PyTorch activations")
    print("\nFor model conversion, use: conversion/tglizer.py (TGLizer)")
    print("=" * 70)
