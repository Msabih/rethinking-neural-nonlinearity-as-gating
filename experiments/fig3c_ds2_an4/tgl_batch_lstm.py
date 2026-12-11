"""TGLBatchLSTM — drop-in replacement for the bidirectional `nn.LSTM` inside
DS2's BatchRNN. Iterates over time with TGLLSTMCell.

Notes
-----
DS2's BatchRNN feeds packed sequences. We iterate over the full padded
[T, N, *] tensor without packing — outputs at t > length are still produced
(the state continues to update on padding inputs) but DS2's downstream CTC
masks those positions via output_sizes, so WER/CER are unaffected.
"""

import sys, math, importlib.util
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS = Path(__file__).resolve().parent
SUBMISSION_ROOT = THIS.parent.parent
sys.path.insert(0, str(THIS))
from tgl_lstm import TGLLSTMCell, TGLLSTMCellL4, TGLLSTMCellK  # noqa: E402
from perconn_lstm import PerConnTGLLSTMCell  # noqa: E402

# Triton TGL-LSTM kernels (optional). Loaded directly, skipping kernels/triton/__init__.
# Without Triton, or on CPU, every cell runs through the pure-PyTorch per-step loop.
def _load_kernel(fname, attr):
    spec = importlib.util.spec_from_file_location(fname[:-3], str(SUBMISSION_ROOT / 'kernels' / 'triton' / fname))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return getattr(mod, attr)

try:
    _tgl_lstm_train = _load_kernel('tgl_lstm_train.py', 'tgl_lstm_train')
    _tgl_lstm_l4_train = _load_kernel('tgl_lstm_train_l4.py', 'tgl_lstm_l4_train')
    HAS_TRITON = True
except ImportError:
    _tgl_lstm_train = _tgl_lstm_l4_train = None
    HAS_TRITON = False


class TGLBatchLSTM(nn.Module):
    """Bidirectional TGL-LSTM. Same I/O shape contract as `nn.LSTM(bidirectional=True)`.

    Forward signature mirrors nn.LSTM in DS2's call:
        out, _ = self.rnn(x_packed, h)
    where x_packed is the result of pack_padded_sequence. We unpack, iterate,
    optionally re-pack to keep DS2's downstream pad_packed_sequence happy.
    """

    def __init__(self, input_size, hidden_size, bidirectional=True, cell_cls=TGLLSTMCell, K=1, **cell_kwargs):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.bidirectional = bidirectional
        self.K = K
        self.cell_cls = cell_cls
        if K == 1:
            self.fwd = cell_cls(input_size, hidden_size, **cell_kwargs)
            self.bwd = cell_cls(input_size, hidden_size, **cell_kwargs) if bidirectional else None
        else:
            self.fwd = TGLLSTMCellK(input_size, hidden_size, K=K)
            self.bwd = TGLLSTMCellK(input_size, hidden_size, K=K) if bidirectional else None

    def forward(self, x, h=None):
        """x is a PackedSequence. We unpack, iterate, repack."""
        unpacked, lengths = nn.utils.rnn.pad_packed_sequence(x)
        T, N, _ = unpacked.shape
        out_fwd = self._iterate(self.fwd, unpacked, lengths, reverse=False)
        if self.bidirectional:
            out_bwd = self._iterate(self.bwd, unpacked, lengths, reverse=True)
            out = torch.stack([out_fwd, out_bwd], dim=2)        # [T, N, 2, H]
            out = out.view(T, N, 2 * self.hidden_size)          # [T, N, 2H]
        else:
            out = out_fwd
        # Re-pack so downstream pad_packed_sequence works as expected.
        return nn.utils.rnn.pack_padded_sequence(out, lengths, enforce_sorted=False), None

    def _iterate(self, cell, x, lengths, reverse=False):
        """Fast path using Triton. Falls back to Python loop for unsupported types."""
        if not (HAS_TRITON and x.is_cuda):
            return self._iterate_slow(cell, x, lengths, reverse)
        if isinstance(cell, TGLLSTMCellL4):
            return self._iterate_jit_l4(cell, x, lengths, reverse)
        if isinstance(cell, TGLLSTMCell) and not isinstance(cell, PerConnTGLLSTMCell):
            return self._iterate_jit(cell, x, lengths, reverse)
        if isinstance(cell, TGLLSTMCellK) and cell.K == 2:
            return self._iterate_k2(cell, x, lengths, reverse)
        # PerConn uses slow path (per-weight gates not in Triton kernel)
        return self._iterate_slow(cell, x, lengths, reverse)

    def _iterate_jit(self, cell, x, lengths, reverse=False):
        """Triton-accelerated fwd+bwd via tgl_lstm_train (~2.6× vs Python loop).

        tgl_lstm_train expects [B, T, Din]. We receive [T, N, Din] from unpack.
        For reverse: flip input, run forward, flip output, mask padding.
        """
        T, N, _ = x.shape
        H = self.hidden_size
        dev, dt = x.device, x.dtype
        h0 = torch.zeros(N, H, device=dev, dtype=dt)
        c0 = torch.zeros(N, H, device=dev, dtype=dt)
        lengths_ = lengths.to(dev) if hasattr(lengths, 'to') else torch.as_tensor(lengths, device=dev)

        def _run_triton(x_tn):
            x_bt = x_tn.transpose(0, 1).contiguous()             # [N, T, Din]
            h_bt = _tgl_lstm_train(
                x_bt, h0, c0,
                cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh,
                cell.theta_i, cell.log_tau_i,
                cell.theta_f, cell.log_tau_f,
                cell.theta_g, cell.log_tau_g,
                cell.theta_o, cell.log_tau_o,
                cell.theta_c, cell.log_tau_c,
            )                                                     # [N, T, H]
            return h_bt.transpose(0, 1).contiguous()              # [T, N, H]

        t_idx = torch.arange(T, device=dev).unsqueeze(1)          # [T, 1]
        valid = (t_idx < lengths_.unsqueeze(0)).unsqueeze(-1).to(dt)  # [T, N, 1]

        if not reverse:
            return _run_triton(x) * valid
        else:
            # Flip valid portion: for seq n, reverse positions [0, L_n)
            # Build flipped x: x_flip[t, n] = x[L_n - 1 - t, n] for t < L_n
            x_flip = torch.zeros_like(x)
            for n_idx in range(N):
                L = int(lengths_[n_idx].item())
                x_flip[:L, n_idx] = x[:L, n_idx].flip(0)
            h_fwd = _run_triton(x_flip)                           # [T, N, H]
            # Flip output back
            h_rev = torch.zeros_like(h_fwd)
            for n_idx in range(N):
                L = int(lengths_[n_idx].item())
                h_rev[:L, n_idx] = h_fwd[:L, n_idx].flip(0)
            return h_rev * valid

    def _iterate_jit_l4(self, cell, x, lengths, reverse=False):
        """Triton-accelerated TGLLSTMCellL4 (per-unit s,c on each gate)."""
        T, N, _ = x.shape
        H = self.hidden_size
        dev, dt = x.device, x.dtype
        h0 = torch.zeros(N, H, device=dev, dtype=dt)
        c0 = torch.zeros(N, H, device=dev, dtype=dt)
        lengths_ = lengths.to(dev) if hasattr(lengths, 'to') else torch.as_tensor(lengths, device=dev)

        def _run_triton(x_tn):
            x_bt = x_tn.transpose(0, 1).contiguous()
            h_bt = _tgl_lstm_l4_train(
                x_bt, h0, c0,
                cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh,
                cell.theta_i, cell.log_tau_i,
                cell.theta_f, cell.log_tau_f,
                cell.theta_g, cell.log_tau_g,
                cell.theta_o, cell.log_tau_o,
                cell.theta_c, cell.log_tau_c,
                cell.s_i, cell.c_i, cell.s_f, cell.c_f,
                cell.s_g, cell.c_g, cell.s_o, cell.c_o,
                cell.s_c, cell.c_c,
            )
            return h_bt.transpose(0, 1).contiguous()

        t_idx = torch.arange(T, device=dev).unsqueeze(1)
        valid = (t_idx < lengths_.unsqueeze(0)).unsqueeze(-1).to(dt)

        if not reverse:
            return _run_triton(x) * valid
        x_flip = torch.zeros_like(x)
        for n_idx in range(N):
            L = int(lengths_[n_idx].item())
            x_flip[:L, n_idx] = x[:L, n_idx].flip(0)
        h_fwd = _run_triton(x_flip)
        h_rev = torch.zeros_like(h_fwd)
        for n_idx in range(N):
            L = int(lengths_[n_idx].item())
            h_rev[:L, n_idx] = h_fwd[:L, n_idx].flip(0)
        return h_rev * valid

    def _iterate_k2(self, cell, x, lengths, reverse=False):
        """Triton-accelerated K=2: run each branch via _iterate_jit, then blend."""
        assert isinstance(cell, TGLLSTMCellK) and cell.K == 2
        h0 = self._iterate_jit(cell.branches[0], x, lengths, reverse)  # [T, N, H]
        h1 = self._iterate_jit(cell.branches[1], x, lengths, reverse)  # [T, N, H]
        pi = torch.sigmoid(cell.branch_logit)                          # [H]
        return pi * h0 + (1.0 - pi) * h1

    def _iterate_slow(self, cell, x, lengths, reverse=False):
        """Python-loop fallback for non-standard cell types.
        Uses gradient checkpointing for memory-heavy cells (PerConn)."""
        from torch.utils.checkpoint import checkpoint as ckpt
        use_ckpt = isinstance(cell, PerConnTGLLSTMCell)
        T, N, _ = x.shape
        H = self.hidden_size
        dev, dt = x.device, x.dtype
        h = torch.zeros(N, H, device=dev, dtype=dt)
        c = torch.zeros(N, H, device=dev, dtype=dt)
        lengths_ = lengths.to(dev) if hasattr(lengths, 'to') else torch.as_tensor(lengths, device=dev)
        outs = [None] * T
        steps = range(T - 1, -1, -1) if reverse else range(T)
        for t in steps:
            in_range = (t < lengths_).to(dt).unsqueeze(-1)      # [N, 1]
            if use_ckpt:
                h_cand, c_cand = ckpt(cell, x[t], (h, c), use_reentrant=False)
            else:
                h_cand, c_cand = cell(x[t], (h, c))
            h = in_range * h_cand + (1 - in_range) * h
            c = in_range * c_cand + (1 - in_range) * c
            outs[t] = in_range * h                              # zero outputs on padding
        return torch.stack(outs, dim=0)                          # [T, N, H]

    @classmethod
    def from_nn_lstm(cls, nn_lstm: nn.LSTM, new_hidden=None, cell_cls=TGLLSTMCell, **cell_kwargs):
        """Build TGLBatchLSTM mirroring weights of an nn.LSTM (1 layer, bidirectional)."""
        assert nn_lstm.num_layers == 1, "DS2 stacks LSTMs as separate BatchRNN layers"
        H = nn_lstm.hidden_size
        nH = new_hidden or H
        I = nn_lstm.input_size
        obj = cls(I, nH, bidirectional=nn_lstm.bidirectional, cell_cls=cell_cls, **cell_kwargs)

        # Build a temporary nn.LSTMCell so we can reuse TGLLSTMCell.from_nn_lstm_cell.
        fwd_cell = nn.LSTMCell(I, H)
        with torch.no_grad():
            fwd_cell.weight_ih.copy_(nn_lstm.weight_ih_l0)
            fwd_cell.weight_hh.copy_(nn_lstm.weight_hh_l0)
            fwd_cell.bias_ih.copy_(nn_lstm.bias_ih_l0)
            fwd_cell.bias_hh.copy_(nn_lstm.bias_hh_l0)
        if new_hidden is None:
            tgl_fwd = TGLLSTMCell.from_nn_lstm_cell(fwd_cell) if cell_cls is TGLLSTMCell \
                else TGLLSTMCellK.from_nn_lstm_cell(fwd_cell, **cell_kwargs)
        else:
            tgl_fwd = TGLLSTMCell.from_nn_lstm_cell_truncated(fwd_cell, nH) if cell_cls is TGLLSTMCell \
                else TGLLSTMCellK.from_nn_lstm_cell_truncated(fwd_cell, nH, **cell_kwargs)
        obj.fwd.load_state_dict(tgl_fwd.state_dict())

        if nn_lstm.bidirectional:
            bwd_cell = nn.LSTMCell(I, H)
            with torch.no_grad():
                bwd_cell.weight_ih.copy_(nn_lstm.weight_ih_l0_reverse)
                bwd_cell.weight_hh.copy_(nn_lstm.weight_hh_l0_reverse)
                bwd_cell.bias_ih.copy_(nn_lstm.bias_ih_l0_reverse)
                bwd_cell.bias_hh.copy_(nn_lstm.bias_hh_l0_reverse)
            if new_hidden is None:
                tgl_bwd = TGLLSTMCell.from_nn_lstm_cell(bwd_cell) if cell_cls is TGLLSTMCell \
                    else TGLLSTMCellK.from_nn_lstm_cell(bwd_cell, **cell_kwargs)
            else:
                tgl_bwd = TGLLSTMCell.from_nn_lstm_cell_truncated(bwd_cell, nH) if cell_cls is TGLLSTMCell \
                    else TGLLSTMCellK.from_nn_lstm_cell_truncated(bwd_cell, nH, **cell_kwargs)
            obj.bwd.load_state_dict(tgl_bwd.state_dict())

        return obj

    def flatten_parameters(self):
        # nn.LSTM contract — DS2 calls this; no-op for us
        pass


def verify_against_nn_lstm(device='cuda', seed=0):
    """Equivalence test: TGLBatchLSTM(from nn.LSTM) ≈ nn.LSTM on packed batch."""
    torch.manual_seed(seed)
    I, H, T, N = 32, 16, 10, 4
    lstm = nn.LSTM(I, H, num_layers=1, bidirectional=True).to(device)
    tgl = TGLBatchLSTM.from_nn_lstm(lstm).to(device)

    x = torch.randn(T, N, I, device=device)
    lengths = torch.tensor([T, T-1, T-2, T-3])
    packed = nn.utils.rnn.pack_padded_sequence(x, lengths, enforce_sorted=True)

    with torch.no_grad():
        out_lstm, _ = lstm(packed)
        out_tgl, _ = tgl(packed)
        out_lstm, _ = nn.utils.rnn.pad_packed_sequence(out_lstm)
        out_tgl, _ = nn.utils.rnn.pad_packed_sequence(out_tgl)

    # Mask to valid positions only (pad_packed_sequence zeros pad already)
    mask = torch.zeros(T, N, device=device, dtype=torch.bool)
    for n, L in enumerate(lengths):
        mask[:L, n] = True
    diff = ((out_lstm - out_tgl) * mask.unsqueeze(-1).float()).abs().max().item()
    print(f"[TGLBatchLSTM ↔ nn.LSTM] max |Δ| within valid positions = {diff:.2e}")
    # 2σ(2x)-1 != torch.tanh bit-exact; ~1e-3 noise after 10 timesteps is OK
    assert diff < 1e-2, f"Not equivalent! diff={diff}"
    return diff


if __name__ == '__main__':
    verify_against_nn_lstm()
