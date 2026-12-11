"""TGLLinear — Triton-accelerated TGL Linear layer (K=2, per-weight gating)."""

import math
import torch
import torch.nn as nn

from .kernel import tgl_perweight_soft
from ._reshape import flatten_leading, unflatten_leading


class TGLLinear(nn.Module):
    """
    TGL Linear: y[o] = sum_i W_eff[o,i] * x[i]
    where W_eff[o,i] = W2[o,i] + g(x[i], theta[o,i], tau[o,i]) * (W1[o,i] - W2[o,i])
    and g = sigmoid(tau * (x - theta)).

    Input:  [..., in_features]
    Output: [..., out_features]
    """

    def __init__(self, in_features, out_features, bias=True, tau_init=1.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.W1 = nn.Parameter(torch.empty(out_features, in_features))
        self.W2 = nn.Parameter(torch.empty(out_features, in_features))
        self.theta = nn.Parameter(torch.zeros(out_features, in_features))
        self.log_tau = nn.Parameter(torch.full((out_features, in_features), math.log(tau_init)))

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)

        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_uniform_(self.W1, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.W2, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1 / math.sqrt(self.in_features)
            nn.init.uniform_(self.bias, -bound, bound)

    @property
    def tau(self):
        return self.log_tau.exp()

    def forward(self, x):
        x_flat, leading = flatten_leading(x)
        y_flat = tgl_perweight_soft(x_flat, self.W1, self.W2, self.theta, self.tau)
        y = unflatten_leading(y_flat, leading)
        if self.bias is not None:
            y = y + self.bias
        return y

    @classmethod
    def from_linear_activation(cls, linear, activation='relu', tau=100.0):
        """Create from nn.Linear + activation for equivalence init."""
        layer = cls(linear.in_features, linear.out_features,
                    bias=linear.bias is not None, tau_init=tau)
        W = linear.weight.data.clone()

        with torch.no_grad():
            if activation == 'relu':
                layer.W1.copy_(W)
                layer.W2.zero_()
                layer.theta.zero_()
            elif activation == 'leaky_relu':
                layer.W1.copy_(W)
                layer.W2.copy_(0.01 * W)
                layer.theta.zero_()
            elif activation == 'gelu':
                layer.W1.copy_(W)
                layer.W2.zero_()
                layer.theta.zero_()
                layer.log_tau.fill_(math.log(1.702))
            elif activation == 'silu':
                layer.W1.copy_(W)
                layer.W2.zero_()
                layer.theta.zero_()
                layer.log_tau.fill_(math.log(1.0))
            else:
                layer.W1.copy_(W)
                layer.W2.copy_(W)
                layer.theta.zero_()

            layer.log_tau.fill_(math.log(tau))

            if linear.bias is not None and layer.bias is not None:
                layer.bias.copy_(linear.bias.data)

        return layer

    def extra_repr(self):
        return f'in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}'
