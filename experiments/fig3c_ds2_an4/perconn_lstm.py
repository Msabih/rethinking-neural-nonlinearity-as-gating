"""Per-connection TGL-LSTM cell (Level 3): each weight element gets its own θ, τ.

Standard LSTM:
    gate_j = σ(Σ_k w_{jk} · x_k + b_j)        # activate AFTER sum

Per-connection TGL:
    gate_j = Σ_k σ(τ_{jk} · (w_{jk} · x_k - θ_{jk})) + b_j  # activate BEFORE sum

Much more nonlinear — each connection individually gated.
tanh_c stays per-unit (operates on computed c, not a linear combo).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PerConnTGLLSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        H, I = hidden_size, input_size

        # Standard LSTM weights (same layout as nn.LSTMCell)
        self.weight_ih = nn.Parameter(torch.empty(4*H, I))
        self.weight_hh = nn.Parameter(torch.empty(4*H, H))
        self.bias_ih = nn.Parameter(torch.zeros(4*H))
        self.bias_hh = nn.Parameter(torch.zeros(4*H))

        # Per-connection TGL params for input and recurrent weights
        # θ: shift, log_τ: log-steepness
        self.theta_ih = nn.Parameter(torch.zeros(4*H, I))
        self.log_tau_ih = nn.Parameter(torch.zeros(4*H, I))
        self.theta_hh = nn.Parameter(torch.zeros(4*H, H))
        self.log_tau_hh = nn.Parameter(torch.zeros(4*H, H))

        # tanh(c) stays per-unit (not per-connection)
        self.theta_c = nn.Parameter(torch.zeros(H))
        self.log_tau_c = nn.Parameter(torch.full((H,), math.log(2.0)))

        # Init weights like nn.LSTMCell
        std = 1.0 / math.sqrt(H)
        nn.init.uniform_(self.weight_ih, -std, std)
        nn.init.uniform_(self.weight_hh, -std, std)
        nn.init.uniform_(self.bias_ih, -std, std)
        nn.init.uniform_(self.bias_hh, -std, std)

        # Init log_tau: sigmoid gates at 0 (τ=1), tanh gates at log(2) (τ=2)
        with torch.no_grad():
            # rows [0:H]=i, [H:2H]=f, [2H:3H]=g, [3H:4H]=o
            # i,f,o use σ → τ=1 → log_τ=0 (already zero)
            # g uses 2σ(2x)-1 → τ=2 → log_τ=log(2)
            self.log_tau_ih[2*H:3*H].fill_(math.log(2.0))
            self.log_tau_hh[2*H:3*H].fill_(math.log(2.0))

    def forward(self, x, state=None):
        H = self.hidden_size
        if state is None:
            h = torch.zeros(x.size(0), H, device=x.device, dtype=x.dtype)
            c = torch.zeros(x.size(0), H, device=x.device, dtype=x.dtype)
        else:
            h, c = state

        tau_ih = self.log_tau_ih.exp()  # [4H, I]
        tau_hh = self.log_tau_hh.exp()  # [4H, H]
        I = self.input_size

        # Per-connection gating: each w*x product gets its own σ(τ(wx - θ))
        # Mean over input dim keeps output in [0,1] for σ gates, [-1,1] for tanh gates
        wx = x.unsqueeze(1) * self.weight_ih.unsqueeze(0)          # [B, 4H, I]
        act_ih = torch.sigmoid(tau_ih * (wx - self.theta_ih))      # [B, 4H, I]
        pre_ih = act_ih.mean(-1)                                    # [B, 4H], in [0,1]

        wh = h.unsqueeze(1) * self.weight_hh.unsqueeze(0)          # [B, 4H, H]
        act_hh = torch.sigmoid(tau_hh * (wh - self.theta_hh))      # [B, 4H, H]
        pre_hh = act_hh.mean(-1)                                    # [B, 4H], in [0,1]

        # Combine: mean of (ih + hh contributions), add bias
        # Each is a mean-of-σ ∈ [0,1], so their mean is also ∈ [0,1]
        gates = (pre_ih + pre_hh) / 2.0 + (self.bias_ih + self.bias_hh) / (I + H)
        gi, gf, gg, go = gates.chunk(4, dim=-1)

        # Gates are already nonlinear (per-connection σ), so use directly
        # i,f,o ∈ [0,1] naturally from mean-of-σ
        # g: convert to [-1,1] range
        i = gi
        f = gf
        g = 2.0 * gg - 1.0  # map [0,1] → [-1,1]
        o = go

        c_new = f * c + i * g
        tau_c = self.log_tau_c.exp()
        tanh_c = 2.0 * torch.sigmoid(tau_c * (c_new - self.theta_c)) - 1.0
        h_new = o * tanh_c
        return h_new, c_new


def test_perconn():
    B, I, H = 4, 32, 16
    cell = PerConnTGLLSTMCell(I, H).cuda()
    x = torch.randn(B, I, device='cuda')
    h = torch.zeros(B, H, device='cuda')
    c = torch.zeros(B, H, device='cuda')
    h_new, c_new = cell(x, (h, c))
    print(f"PerConnTGLLSTMCell: input ({B},{I}) → h ({tuple(h_new.shape)})")
    loss = h_new.sum()
    loss.backward()
    print(f"  grad theta_ih: {cell.theta_ih.grad.abs().mean():.2e}")
    print(f"  grad log_tau_ih: {cell.log_tau_ih.grad.abs().mean():.2e}")
    n = sum(p.numel() for p in cell.parameters())
    n_tgl = cell.theta_ih.numel() + cell.log_tau_ih.numel() + \
            cell.theta_hh.numel() + cell.log_tau_hh.numel() + \
            cell.theta_c.numel() + cell.log_tau_c.numel()
    print(f"  total params: {n:,}  TGL params: {n_tgl:,} ({100*n_tgl/n:.1f}%)")


if __name__ == '__main__':
    test_perconn()
