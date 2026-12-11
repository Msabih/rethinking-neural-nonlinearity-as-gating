"""
TGLLayer — Single entry point for TGL-ifying any standard layer.

Usage:
    from triton_kernels import TGLLayer

    # Auto-detects layer type and dispatches to the right kernel
    tgl = TGLLayer(nn.Linear(768, 3072), activation='relu', tau=100)
    tgl = TGLLayer(nn.Conv2d(64, 128, 3, padding=1), activation='relu')
    tgl = TGLLayer(nn.Conv2d(64, 64, 3, padding=1, groups=64), activation='relu')  # depthwise
    tgl = TGLLayer(nn.Conv2d(128, 256, 1), activation='relu')                       # pointwise
    tgl = TGLLayer(nn.Conv1d(64, 128, 3, padding=1), activation='relu')
"""

import torch.nn as nn

from .linear import TGLLinear
from .conv2d import TGLConv2d
from .conv1d import TGLConv1d
from .pointwise_conv import TGLPointwiseConv2d, TGLPointwiseConv1d
from .grouped_conv import TGLGroupedConv2d


def TGLLayer(module, activation='relu', tau=100.0):
    """
    Convert any standard nn.Module to its TGL equivalent.

    Automatically detects layer type and dispatches to the optimal kernel:
      - nn.Linear         -> TGLLinear (matmul kernel)
      - nn.Conv2d k=1x1   -> TGLPointwiseConv2d (reshape kernel, no unfold)
      - nn.Conv2d dw       -> TGLGroupedConv2d (depthwise = grouped where g==in==out)
      - nn.Conv2d grouped  -> TGLGroupedConv2d (per-group matmul kernel)
      - nn.Conv2d standard -> TGLConv2d (im2col + matmul kernel)
      - nn.Conv1d k=1      -> TGLPointwiseConv1d (reshape kernel)
      - nn.Conv1d standard -> TGLConv1d (1D unfold + matmul kernel)

    Args:
        module: nn.Linear, nn.Conv2d, or nn.Conv1d
        activation: activation being absorbed ('relu', 'gelu', 'silu', 'leaky_relu')
        tau: initial temperature (higher = sharper gate, closer to hard threshold)

    Returns:
        TGL nn.Module with equivalent initialization
    """
    if isinstance(module, nn.Linear):
        return TGLLinear.from_linear_activation(module, activation, tau)

    elif isinstance(module, nn.Conv2d):
        ks = module.kernel_size if isinstance(module.kernel_size, tuple) else (module.kernel_size, module.kernel_size)

        # Depthwise = grouped with groups == in_channels == out_channels.
        # Handled by TGLGroupedConv2d via the standard grouped path below.

        # Pointwise: 1x1 kernel, no groups
        if ks == (1, 1) and module.groups == 1:
            return TGLPointwiseConv2d.from_conv2d_activation(module, activation, tau)

        # Grouped: groups > 1 but not depthwise
        if module.groups > 1:
            return TGLGroupedConv2d.from_conv2d_activation(module, activation, tau) if hasattr(TGLGroupedConv2d, 'from_conv2d_activation') else _grouped_fallback(module, activation, tau)

        # Standard conv2d
        return TGLConv2d.from_conv2d_activation(module, activation, tau)

    elif isinstance(module, nn.Conv1d):
        ks = module.kernel_size if isinstance(module.kernel_size, tuple) else (module.kernel_size,)

        # Pointwise 1D
        if ks[0] == 1 and module.groups == 1:
            # TGLPointwiseConv1d doesn't have from_conv1d_activation, construct manually
            return _pointwise_conv1d_from(module, activation, tau)

        return TGLConv1d.from_conv1d_activation(module, activation, tau)

    else:
        raise TypeError(f"TGLLayer does not support {type(module).__name__}. "
                        f"Supported: nn.Linear, nn.Conv2d, nn.Conv1d")


def _pointwise_conv1d_from(conv, activation, tau):
    """Helper for pointwise Conv1d conversion."""
    import math
    from .pointwise_conv import TGLPointwiseConv1d
    import torch

    layer = TGLPointwiseConv1d(conv.in_channels, conv.out_channels,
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


def _grouped_fallback(module, activation, tau):
    """Fallback for grouped conv without from_conv2d_activation."""
    raise NotImplementedError(
        f"TGLGroupedConv2d.from_conv2d_activation not available. "
        f"Create TGLGroupedConv2d manually for groups={module.groups}.")
