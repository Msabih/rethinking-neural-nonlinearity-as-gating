"""PyTorch fallback for when Triton is unavailable or K > 2."""

import torch


def tgl_perweight_soft_pytorch(x, W1, W2, theta, tau):
    """
    PyTorch reference: per-weight TGL K=2 soft gate.

    Args:
        x: [B, I], W1/W2/theta/tau: [O, I]
    Returns:
        y: [B, O]
    """
    x_exp = x.unsqueeze(1)  # [B, 1, I]
    g = torch.sigmoid(tau.unsqueeze(0) * (x_exp - theta.unsqueeze(0)))  # [B, O, I]
    W_eff = g * W1.unsqueeze(0) + (1 - g) * W2.unsqueeze(0)  # [B, O, I]
    return (W_eff * x_exp).sum(-1)  # [B, O]
