"""TGLLSTMCell: drop-in replacement for nn.LSTMCell with per-unit (θ, τ) on
each of the 4 gates (i, f, g, o) and the final tanh(c_new).

Activation map:
  i = σ(τ_i · (pre_i − θ_i))            input gate      (standard LSTM: σ)
  f = σ(τ_f · (pre_f − θ_f))            forget gate     (standard LSTM: σ)
  g = 2σ(τ_g · (pre_g − θ_g)) − 1       candidate       (standard LSTM: tanh)
  o = σ(τ_o · (pre_o − θ_o))            output gate     (standard LSTM: σ)
  c_new = f · c + i · g
  tanh_c = 2σ(τ_c · (c_new − θ_c)) − 1  final tanh      (standard LSTM: tanh)
  h_new  = o · tanh_c

Exact-equivalence init: θ=0, τ=1 (sigmoid gates) / τ=2 (tanh branches).
Swap-in cost: 10·H extra params (5 activations × 2 TGL scalars each).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class TGLLSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        H = hidden_size
        # Weight layout matches nn.LSTMCell: [i, f, g, o] stacked rows
        self.weight_ih = nn.Parameter(torch.empty(4 * H, input_size))
        self.weight_hh = nn.Parameter(torch.empty(4 * H, H))
        self.bias_ih = nn.Parameter(torch.zeros(4 * H))
        self.bias_hh = nn.Parameter(torch.zeros(4 * H))
        # Match nn.LSTMCell default init (uniform[-k, k] with k=1/sqrt(H))
        std = 1.0 / math.sqrt(H)
        nn.init.uniform_(self.weight_ih, -std, std)
        nn.init.uniform_(self.weight_hh, -std, std)
        nn.init.uniform_(self.bias_ih, -std, std)
        nn.init.uniform_(self.bias_hh, -std, std)
        # TGL params per gate (θ, log τ) — init at identity
        for n in ('i', 'f', 'o'):
            setattr(self, f'theta_{n}', nn.Parameter(torch.zeros(H)))
            setattr(self, f'log_tau_{n}', nn.Parameter(torch.zeros(H)))    # τ=1
        # tanh-branch gates: τ=2 → 2σ(2x) − 1 ≈ tanh(x)
        for n in ('g', 'c'):
            setattr(self, f'theta_{n}', nn.Parameter(torch.zeros(H)))
            setattr(self, f'log_tau_{n}', nn.Parameter(torch.full((H,), math.log(2.0))))

    def forward(self, x, state=None):
        H = self.hidden_size
        if state is None:
            h = torch.zeros(x.size(0), H, device=x.device, dtype=x.dtype)
            c = torch.zeros(x.size(0), H, device=x.device, dtype=x.dtype)
        else:
            h, c = state
        gates = F.linear(x, self.weight_ih, self.bias_ih) + F.linear(h, self.weight_hh, self.bias_hh)
        gi, gf, gg, go = gates.chunk(4, dim=-1)
        tau_i = self.log_tau_i.exp(); tau_f = self.log_tau_f.exp()
        tau_g = self.log_tau_g.exp(); tau_o = self.log_tau_o.exp()
        tau_c = self.log_tau_c.exp()
        i = torch.sigmoid(tau_i * (gi - self.theta_i))
        f = torch.sigmoid(tau_f * (gf - self.theta_f))
        g = 2.0 * torch.sigmoid(tau_g * (gg - self.theta_g)) - 1.0
        o = torch.sigmoid(tau_o * (go - self.theta_o))
        c_new = f * c + i * g
        tanh_c = 2.0 * torch.sigmoid(tau_c * (c_new - self.theta_c)) - 1.0
        h_new = o * tanh_c
        return h_new, c_new

    @classmethod
    def from_nn_lstm_cell(cls, lstm_cell: nn.LSTMCell):
        """Copy weights from nn.LSTMCell; TGL params init at identity so the
        TGL cell's forward output == nn.LSTMCell's forward output."""
        obj = cls(lstm_cell.input_size, lstm_cell.hidden_size)
        with torch.no_grad():
            obj.weight_ih.copy_(lstm_cell.weight_ih)
            obj.weight_hh.copy_(lstm_cell.weight_hh)
            obj.bias_ih.copy_(lstm_cell.bias_ih)
            obj.bias_hh.copy_(lstm_cell.bias_hh)
        return obj

    @classmethod
    def from_nn_lstm_cell_truncated(cls, lstm_cell: nn.LSTMCell, new_H: int):
        """Width-truncated init: take first new_H of each gate's rows/cols from
        pretrained weights. Input dim unchanged."""
        old_H = lstm_cell.hidden_size
        assert 0 < new_H <= old_H
        inp = lstm_cell.input_size
        obj = cls(inp, new_H)
        with torch.no_grad():
            # Weights are laid out as [4H, ...] stacked [i, f, g, o]. Take first new_H of each gate.
            w_ih = lstm_cell.weight_ih.view(4, old_H, inp)[:, :new_H, :].reshape(4 * new_H, inp)
            w_hh = lstm_cell.weight_hh.view(4, old_H, old_H)[:, :new_H, :new_H].reshape(4 * new_H, new_H)
            b_ih = lstm_cell.bias_ih.view(4, old_H)[:, :new_H].reshape(4 * new_H)
            b_hh = lstm_cell.bias_hh.view(4, old_H)[:, :new_H].reshape(4 * new_H)
            obj.weight_ih.copy_(w_ih)
            obj.weight_hh.copy_(w_hh)
            obj.bias_ih.copy_(b_ih)
            obj.bias_hh.copy_(b_hh)
        return obj


class TGLLSTMCellL4(TGLLSTMCell):
    """Level 4: TGLLSTMCell + per-unit (s, c) output affine on each gate.

    gate = c_gate + s_gate · σ(τ(pre - θ))

    Exact-equivalence init: s=1, c=0 for sigmoid gates (range [0,1]);
    s=1, c=0 for tanh gates (range [-1,1] via 2σ-1 already in base class).
    Adds 10·H params (5 gates × 2 scalars).
    """

    def __init__(self, input_size, hidden_size):
        super().__init__(input_size, hidden_size)
        H = hidden_size
        # (s, c) per gate — init at identity: s=1, c=0
        for n in ('i', 'f', 'g', 'o', 'c'):
            setattr(self, f's_{n}', nn.Parameter(torch.ones(H)))
            setattr(self, f'c_{n}', nn.Parameter(torch.zeros(H)))

    def forward(self, x, state=None):
        H = self.hidden_size
        if state is None:
            h = torch.zeros(x.size(0), H, device=x.device, dtype=x.dtype)
            c = torch.zeros(x.size(0), H, device=x.device, dtype=x.dtype)
        else:
            h, c = state
        gates = F.linear(x, self.weight_ih, self.bias_ih) + F.linear(h, self.weight_hh, self.bias_hh)
        gi, gf, gg, go = gates.chunk(4, dim=-1)
        tau_i = self.log_tau_i.exp(); tau_f = self.log_tau_f.exp()
        tau_g = self.log_tau_g.exp(); tau_o = self.log_tau_o.exp()
        tau_c = self.log_tau_c.exp()
        # Level 4: gate = c + s · base_activation
        i = self.c_i + self.s_i * torch.sigmoid(tau_i * (gi - self.theta_i))
        f = self.c_f + self.s_f * torch.sigmoid(tau_f * (gf - self.theta_f))
        g = self.c_g + self.s_g * (2.0 * torch.sigmoid(tau_g * (gg - self.theta_g)) - 1.0)
        o = self.c_o + self.s_o * torch.sigmoid(tau_o * (go - self.theta_o))
        c_new = f * c + i * g
        tanh_c = self.c_c + self.s_c * (2.0 * torch.sigmoid(tau_c * (c_new - self.theta_c)) - 1.0)
        h_new = o * tanh_c
        return h_new, c_new


class TGLLSTMCellK(nn.Module):
    """K untied TGL-LSTM branches with per-unit blend. K independent (h, c)
    trajectories; output h is a per-unit π·h_0 + (1−π)·h_1 blend. Each branch
    keeps its own cell state c_k (no blending on c, avoids state pollution)."""

    def __init__(self, input_size, hidden_size, K=2):
        super().__init__()
        assert K == 2
        self.K = K
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.branches = nn.ModuleList([TGLLSTMCell(input_size, hidden_size) for _ in range(K)])
        self.branch_logit = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, x, state=None):
        # state: tuple of K tuples (h_k, c_k). Or None.
        if state is None:
            states = [None] * self.K
        else:
            states = state
        new_states = []
        h_outs = []
        for k, br in enumerate(self.branches):
            h_k, c_k = br(x, states[k])
            h_outs.append(h_k)
            new_states.append((h_k, c_k))
        pi = torch.sigmoid(self.branch_logit)                   # [H]
        h_blend = pi * h_outs[0] + (1.0 - pi) * h_outs[1]
        return h_blend, tuple(new_states)

    @classmethod
    def from_nn_lstm_cell(cls, lstm_cell: nn.LSTMCell, K=2):
        """Exact-equivalence init: both branches are identical copies of
        lstm_cell, branch_logit = 5 + randn·0.5 per unit → π ≈ 0.99."""
        obj = cls(lstm_cell.input_size, lstm_cell.hidden_size, K=K)
        with torch.no_grad():
            for br in obj.branches:
                br.weight_ih.copy_(lstm_cell.weight_ih)
                br.weight_hh.copy_(lstm_cell.weight_hh)
                br.bias_ih.copy_(lstm_cell.bias_ih)
                br.bias_hh.copy_(lstm_cell.bias_hh)
            obj.branch_logit.copy_(torch.randn_like(obj.branch_logit) * 0.5 + 5.0)
        return obj

    @classmethod
    def from_nn_lstm_cell_truncated(cls, lstm_cell: nn.LSTMCell, new_H: int, K=2):
        """Width-truncated K=2 init: both branches share the same truncation of
        pretrained LSTM weights. Symmetry breaks via per-unit branch_logit noise."""
        obj = cls(lstm_cell.input_size, new_H, K=K)
        with torch.no_grad():
            src = TGLLSTMCell.from_nn_lstm_cell_truncated(lstm_cell, new_H)
            for br in obj.branches:
                br.weight_ih.copy_(src.weight_ih)
                br.weight_hh.copy_(src.weight_hh)
                br.bias_ih.copy_(src.bias_ih)
                br.bias_hh.copy_(src.bias_hh)
            obj.branch_logit.copy_(torch.randn_like(obj.branch_logit) * 0.5 + 5.0)
        return obj


def verify_tgl_lstm_equivalence(device='cuda', seed=1):
    """At identity-init TGL params, TGLLSTMCell.forward must match nn.LSTMCell."""
    torch.manual_seed(seed)
    std = nn.LSTMCell(64, 32).to(device)
    tgl = TGLLSTMCell.from_nn_lstm_cell(std).to(device)

    x = torch.randn(8, 64, device=device)
    h = torch.randn(8, 32, device=device)
    c = torch.randn(8, 32, device=device)

    with torch.no_grad():
        h_std, c_std = std(x, (h, c))
        h_tgl, c_tgl = tgl(x, (h, c))

    dh = (h_std - h_tgl).abs().max().item()
    dc = (c_std - c_tgl).abs().max().item()
    print(f'[TGLLSTMCell identity] dh={dh:.2e}  dc={dc:.2e}')
    assert dh < 1e-5 and dc < 1e-5, 'Not equivalent at init'
    print('TGLLSTMCell == nn.LSTMCell at identity-init ✓')
    return dh, dc


if __name__ == '__main__':
    verify_tgl_lstm_equivalence()
