"""
TGL activation modules for RNN gates.

Drop-in replacements for nn.Sigmoid and nn.Tanh with learnable
per-connection theta/tau parameters.

    TGLSigmoid: g(x; theta, tau) = sigmoid(tau * (x - theta))
    TGLTanh:    g(x; theta, tau) = 2*sigmoid(tau * (x - theta)) - 1
"""

import math
import torch
import torch.nn as nn


class TGLSigmoid(nn.Module):
    """
    Learnable sigmoid: g(x; theta, tau) = sigmoid(tau * (x - theta)).

    Standard sigmoid is the special case theta=0, tau=1.
    Per-connection: theta[H], tau[H] -- one per hidden unit.

    At init: matches standard sigmoid exactly.
    During training: theta and tau adapt per unit.
    """

    def __init__(self, features: int, per_connection: bool = True):
        super().__init__()
        if per_connection:
            self.theta = nn.Parameter(torch.zeros(features))
            self.log_tau = nn.Parameter(torch.zeros(features))  # tau=1.0 at init
        else:
            self.theta = nn.Parameter(torch.zeros(1))
            self.log_tau = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        tau = self.log_tau.exp()
        return torch.sigmoid(tau * (x - self.theta))


class TGLTanh(nn.Module):
    """
    Learnable tanh: 2*sigmoid(tau*(x - theta)) - 1.

    Standard tanh is the special case theta=0, tau=2.
    Paper Table 2: tanh(x) = sigma(2x)(+1) + (1-sigma(2x))(-1) = 2*sigma(2x) - 1.

    Per-connection: theta[H], tau[H] -- one per hidden unit.
    """

    def __init__(self, features: int, per_connection: bool = True):
        super().__init__()
        if per_connection:
            self.theta = nn.Parameter(torch.zeros(features))
            self.log_tau = nn.Parameter(torch.full((features,), math.log(2.0)))  # tau=2.0
        else:
            self.theta = nn.Parameter(torch.zeros(1))
            self.log_tau = nn.Parameter(torch.full((1,), math.log(2.0)))

    def forward(self, x):
        tau = self.log_tau.exp()
        return 2.0 * torch.sigmoid(tau * (x - self.theta)) - 1.0
