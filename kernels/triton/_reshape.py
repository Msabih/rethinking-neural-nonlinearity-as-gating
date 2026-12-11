"""Shared reshape/unfold/fold utilities for TGL layer wrappers."""

import torch
import torch.nn.functional as F
from typing import Tuple, Union


def _pair(x):
    if isinstance(x, int):
        return (x, x)
    return tuple(x)


def flatten_leading(x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, ...]]:
    """Flatten [..., I] -> [N, I], returning original leading shape."""
    leading_shape = x.shape[:-1]
    return x.reshape(-1, x.shape[-1]), leading_shape


def unflatten_leading(y: torch.Tensor, leading_shape: Tuple[int, ...]) -> torch.Tensor:
    """Reshape [N, O] -> [*leading_shape, O]."""
    return y.reshape(*leading_shape, y.shape[-1])


def compute_output_size_2d(H, W, kernel_size, stride, padding, dilation):
    kH, kW = _pair(kernel_size)
    sH, sW = _pair(stride)
    pH, pW = _pair(padding)
    dH, dW = _pair(dilation)
    Ho = (H + 2 * pH - dH * (kH - 1) - 1) // sH + 1
    Wo = (W + 2 * pW - dW * (kW - 1) - 1) // sW + 1
    return Ho, Wo


def im2col_2d(x, kernel_size, stride, padding, dilation):
    """[B, C, H, W] -> [B*Ho*Wo, C*kH*kW] via F.unfold."""
    kernel_size = _pair(kernel_size)
    stride = _pair(stride)
    padding = _pair(padding)
    dilation = _pair(dilation)

    cols = F.unfold(x, kernel_size, dilation=dilation, padding=padding, stride=stride)
    # cols: [B, C*kH*kW, Ho*Wo]
    B = x.shape[0]
    cols = cols.permute(0, 2, 1).reshape(-1, cols.shape[1])  # [B*Ho*Wo, C*kH*kW]
    return cols


def im2col_1d(x, kernel_size, stride, padding, dilation):
    """[B, C, L] -> [B*Lo, C*k] via F.unfold on [B, C, 1, L]."""
    x_4d = x.unsqueeze(2)  # [B, C, 1, L]
    cols = F.unfold(x_4d, (1, kernel_size), dilation=(1, dilation),
                    padding=(0, padding), stride=(1, stride))
    # cols: [B, C*k, Lo]
    cols = cols.permute(0, 2, 1).reshape(-1, cols.shape[1])  # [B*Lo, C*k]
    return cols
