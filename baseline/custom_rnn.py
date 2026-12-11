#!/usr/bin/env python3
"""
Custom LSTM and GRU implementations with explicit activation modules.

These allow TGL conversion of the internal Sigmoid and Tanh activations,
unlike PyTorch's fused nn.LSTM/nn.GRU which have internal activations.

For TGL testing:
- LSTM: 3 Sigmoid (i,f,o gates) + 2 Tanh (g, h) per layer
- GRU: 2 Sigmoid (r,z gates) + 1 Tanh (n) per layer
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional


class ExplicitLSTMCell(nn.Module):
    """
    LSTM cell with explicit nn.Sigmoid and nn.Tanh modules.

    Standard LSTM equations:
        i = σ(W_ii·x + b_ii + W_hi·h + b_hi)  # input gate
        f = σ(W_if·x + b_if + W_hf·h + b_hf)  # forget gate
        g = tanh(W_ig·x + b_ig + W_hg·h + b_hg)  # cell gate
        o = σ(W_io·x + b_io + W_ho·h + b_ho)  # output gate
        c' = f * c + i * g
        h' = o * tanh(c')
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Combined input projection (4 gates at once)
        self.W_i = nn.Linear(input_size, 4 * hidden_size)
        self.W_h = nn.Linear(hidden_size, 4 * hidden_size, bias=False)

        # Explicit activation modules (these get converted by TGL)
        self.sigmoid_i = nn.Sigmoid()  # input gate
        self.sigmoid_f = nn.Sigmoid()  # forget gate
        self.sigmoid_o = nn.Sigmoid()  # output gate
        self.tanh_g = nn.Tanh()        # cell gate
        self.tanh_h = nn.Tanh()        # hidden output

    def forward(self, x: torch.Tensor,
                state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
                ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            x: Input tensor (batch, input_size)
            state: Tuple of (h, c) each (batch, hidden_size)

        Returns:
            h': New hidden state
            (h', c'): New state tuple
        """
        batch_size = x.size(0)

        if state is None:
            h = torch.zeros(batch_size, self.hidden_size, device=x.device, dtype=x.dtype)
            c = torch.zeros(batch_size, self.hidden_size, device=x.device, dtype=x.dtype)
        else:
            h, c = state

        # Combined projection
        gates = self.W_i(x) + self.W_h(h)

        # Split into 4 gates
        i_gate, f_gate, g_gate, o_gate = gates.chunk(4, dim=1)

        # Apply activations (these are what TGL converts)
        i = self.sigmoid_i(i_gate)
        f = self.sigmoid_f(f_gate)
        g = self.tanh_g(g_gate)
        o = self.sigmoid_o(o_gate)

        # Cell and hidden update
        c_new = f * c + i * g
        h_new = o * self.tanh_h(c_new)

        return h_new, (h_new, c_new)


class ExplicitGRUCell(nn.Module):
    """
    GRU cell with explicit nn.Sigmoid and nn.Tanh modules.

    Standard GRU equations:
        r = σ(W_ir·x + b_ir + W_hr·h + b_hr)  # reset gate
        z = σ(W_iz·x + b_iz + W_hz·h + b_hz)  # update gate
        n = tanh(W_in·x + b_in + r * (W_hn·h + b_hn))  # new gate
        h' = (1 - z) * n + z * h
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Projections for r and z gates
        self.W_i_rz = nn.Linear(input_size, 2 * hidden_size)
        self.W_h_rz = nn.Linear(hidden_size, 2 * hidden_size, bias=False)

        # Projections for n gate
        self.W_i_n = nn.Linear(input_size, hidden_size)
        self.W_h_n = nn.Linear(hidden_size, hidden_size)

        # Explicit activation modules
        self.sigmoid_r = nn.Sigmoid()  # reset gate
        self.sigmoid_z = nn.Sigmoid()  # update gate
        self.tanh_n = nn.Tanh()        # new gate

    def forward(self, x: torch.Tensor,
                h: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input tensor (batch, input_size)
            h: Hidden state (batch, hidden_size)

        Returns:
            h': New hidden state
            h': Same (for API compatibility)
        """
        batch_size = x.size(0)

        if h is None:
            h = torch.zeros(batch_size, self.hidden_size, device=x.device, dtype=x.dtype)

        # r and z gates
        rz_gates = self.W_i_rz(x) + self.W_h_rz(h)
        r_gate, z_gate = rz_gates.chunk(2, dim=1)

        r = self.sigmoid_r(r_gate)
        z = self.sigmoid_z(z_gate)

        # n gate (with reset)
        n_gate = self.W_i_n(x) + r * self.W_h_n(h)
        n = self.tanh_n(n_gate)

        # Hidden update
        h_new = (1 - z) * n + z * h

        return h_new, h_new


class ExplicitLSTM(nn.Module):
    """Multi-layer LSTM with explicit activations."""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1,
                 batch_first: bool = True, dropout: float = 0.0):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.batch_first = batch_first

        self.cells = nn.ModuleList()
        for i in range(num_layers):
            cell_input_size = input_size if i == 0 else hidden_size
            self.cells.append(ExplicitLSTMCell(cell_input_size, hidden_size))

        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

    def forward(self, x: torch.Tensor,
                state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
                ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            x: Input (batch, seq, input) if batch_first else (seq, batch, input)
            state: Tuple of (h, c) each (num_layers, batch, hidden)

        Returns:
            output: (batch, seq, hidden) or (seq, batch, hidden)
            (h_n, c_n): Final states
        """
        if not self.batch_first:
            x = x.transpose(0, 1)

        batch_size, seq_len, _ = x.size()

        # Initialize states
        if state is None:
            h_list = [None] * self.num_layers
            c_list = [None] * self.num_layers
        else:
            h_list = [state[0][i] for i in range(self.num_layers)]
            c_list = [state[1][i] for i in range(self.num_layers)]

        # Process sequence
        outputs = []
        for t in range(seq_len):
            x_t = x[:, t, :]

            for i, cell in enumerate(self.cells):
                state_i = (h_list[i], c_list[i]) if h_list[i] is not None else None
                x_t, (h_list[i], c_list[i]) = cell(x_t, state_i)

                if self.dropout is not None and i < self.num_layers - 1:
                    x_t = self.dropout(x_t)

            outputs.append(x_t)

        output = torch.stack(outputs, dim=1)
        h_n = torch.stack(h_list, dim=0)
        c_n = torch.stack(c_list, dim=0)

        if not self.batch_first:
            output = output.transpose(0, 1)

        return output, (h_n, c_n)


class ExplicitGRU(nn.Module):
    """
    Multi-layer GRU with explicit activations.

    Fast path: pre-computes input projections for all timesteps in one
    batched GEMM per layer, then only loops over timesteps for the small
    recurrent GEMM (W_h @ h) + gate activations.

    This is ~5-10x faster than naive per-timestep forward for long sequences.
    """

    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1,
                 batch_first: bool = True, dropout: float = 0.0):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.batch_first = batch_first

        self.cells = nn.ModuleList()
        for i in range(num_layers):
            cell_input_size = input_size if i == 0 else hidden_size
            self.cells.append(ExplicitGRUCell(cell_input_size, hidden_size))

        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

    def forward(self, x: torch.Tensor,
                h: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input (batch, seq, input) if batch_first else (seq, batch, input)
            h: Hidden state (num_layers, batch, hidden)

        Returns:
            output: (batch, seq, hidden) or (seq, batch, hidden)
            h_n: Final hidden state
        """
        if not self.batch_first:
            x = x.transpose(0, 1)

        batch_size, seq_len, _ = x.size()
        H = self.hidden_size

        # Initialize states
        if h is None:
            h_list = [torch.zeros(batch_size, H, device=x.device, dtype=x.dtype)
                      for _ in range(self.num_layers)]
        else:
            h_list = [h[i] for i in range(self.num_layers)]

        # Process each layer with pre-computed input projections
        layer_input = x
        for i, cell in enumerate(self.cells):
            # Pre-compute ALL input projections for this layer in one batched GEMM
            # x_rz_proj: [B, T, 2H], x_n_proj: [B, T, H]
            x_rz_proj = cell.W_i_rz(layer_input)   # [B, T, 2H] — one big GEMM
            x_n_proj = cell.W_i_n(layer_input)      # [B, T, H]  — one big GEMM

            h_t = h_list[i]
            outputs_layer = []

            # Only loop for recurrent part (small GEMMs: [B, H] @ [H, 2H] and [B, H] @ [H, H])
            for t in range(seq_len):
                rz_gates = x_rz_proj[:, t] + cell.W_h_rz(h_t)
                r_gate, z_gate = rz_gates.chunk(2, dim=1)

                r = cell.sigmoid_r(r_gate)
                z = cell.sigmoid_z(z_gate)

                n_gate = x_n_proj[:, t] + r * cell.W_h_n(h_t)
                n = cell.tanh_n(n_gate)

                h_t = (1 - z) * n + z * h_t
                outputs_layer.append(h_t)

            h_list[i] = h_t
            layer_input = torch.stack(outputs_layer, dim=1)

            if self.dropout is not None and i < self.num_layers - 1:
                layer_input = self.dropout(layer_input)

        output = layer_input
        h_n = torch.stack(h_list, dim=0)

        if not self.batch_first:
            output = output.transpose(0, 1)

        return output, h_n


class LSTMClassifier(nn.Module):
    """Simple LSTM classifier for sequence classification."""

    def __init__(self, vocab_size: int = 10000, embed_dim: int = 256,
                 hidden_size: int = 512, num_layers: int = 2, num_classes: int = 10):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = ExplicitLSTM(embed_dim, hidden_size, num_layers, batch_first=True)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Token indices (batch, seq_len)
        Returns:
            logits: (batch, num_classes)
        """
        x = self.embedding(x)
        output, (h_n, c_n) = self.lstm(x)
        # Use last hidden state
        return self.classifier(h_n[-1])


class GRUClassifier(nn.Module):
    """Simple GRU classifier for sequence classification."""

    def __init__(self, vocab_size: int = 10000, embed_dim: int = 256,
                 hidden_size: int = 512, num_layers: int = 2, num_classes: int = 10):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.gru = ExplicitGRU(embed_dim, hidden_size, num_layers, batch_first=True)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embedding(x)
        output, h_n = self.gru(x)
        return self.classifier(h_n[-1])


def count_activations(model: nn.Module) -> dict:
    """Count Sigmoid and Tanh activations in model."""
    counts = {'Sigmoid': 0, 'Tanh': 0}
    for name, module in model.named_modules():
        if isinstance(module, nn.Sigmoid):
            counts['Sigmoid'] += 1
        elif isinstance(module, nn.Tanh):
            counts['Tanh'] += 1
    return counts


def convert_lstm_weights(pytorch_lstm: nn.LSTM, explicit_lstm: ExplicitLSTM) -> None:
    """
    Convert weights from PyTorch nn.LSTM to our ExplicitLSTM.

    This allows loading pretrained nn.LSTM models into our TGL-convertible version.

    PyTorch LSTM weight layout:
    - weight_ih_l{layer}: (4*hidden_size, input_size) for gates [i, f, g, o]
    - weight_hh_l{layer}: (4*hidden_size, hidden_size)
    - bias_ih_l{layer}: (4*hidden_size)
    - bias_hh_l{layer}: (4*hidden_size)

    Our ExplicitLSTMCell:
    - W_i: Linear(input_size, 4*hidden_size) with bias = bias_ih + bias_hh
    - W_h: Linear(hidden_size, 4*hidden_size) no bias
    """
    assert pytorch_lstm.num_layers == explicit_lstm.num_layers
    assert pytorch_lstm.hidden_size == explicit_lstm.hidden_size
    assert pytorch_lstm.input_size == explicit_lstm.input_size

    for layer_idx in range(pytorch_lstm.num_layers):
        # Get PyTorch LSTM weights
        weight_ih = getattr(pytorch_lstm, f'weight_ih_l{layer_idx}')
        weight_hh = getattr(pytorch_lstm, f'weight_hh_l{layer_idx}')
        bias_ih = getattr(pytorch_lstm, f'bias_ih_l{layer_idx}')
        bias_hh = getattr(pytorch_lstm, f'bias_hh_l{layer_idx}')

        # Get our cell
        cell = explicit_lstm.cells[layer_idx]

        # Copy weights
        with torch.no_grad():
            cell.W_i.weight.copy_(weight_ih)
            cell.W_i.bias.copy_(bias_ih + bias_hh)  # Combine biases
            cell.W_h.weight.copy_(weight_hh)


def convert_gru_weights(pytorch_gru: nn.GRU, explicit_gru: ExplicitGRU) -> None:
    """
    Convert weights from PyTorch nn.GRU to our ExplicitGRU.

    PyTorch GRU weight layout:
    - weight_ih_l{layer}: (3*hidden_size, input_size) for gates [r, z, n]
    - weight_hh_l{layer}: (3*hidden_size, hidden_size)
    - bias_ih_l{layer}: (3*hidden_size)
    - bias_hh_l{layer}: (3*hidden_size)

    Our ExplicitGRUCell:
    - W_i_rz: Linear(input_size, 2*hidden_size)
    - W_h_rz: Linear(hidden_size, 2*hidden_size) no bias
    - W_i_n: Linear(input_size, hidden_size)
    - W_h_n: Linear(hidden_size, hidden_size)
    """
    assert pytorch_gru.num_layers == explicit_gru.num_layers
    assert pytorch_gru.hidden_size == explicit_gru.hidden_size
    assert pytorch_gru.input_size == explicit_gru.input_size

    for layer_idx in range(pytorch_gru.num_layers):
        # Get PyTorch GRU weights
        weight_ih = getattr(pytorch_gru, f'weight_ih_l{layer_idx}')
        weight_hh = getattr(pytorch_gru, f'weight_hh_l{layer_idx}')
        bias_ih = getattr(pytorch_gru, f'bias_ih_l{layer_idx}')
        bias_hh = getattr(pytorch_gru, f'bias_hh_l{layer_idx}')

        H = pytorch_gru.hidden_size

        # Get our cell
        cell = explicit_gru.cells[layer_idx]

        with torch.no_grad():
            # r and z gates (first 2*H)
            cell.W_i_rz.weight.copy_(weight_ih[:2*H])
            cell.W_i_rz.bias.copy_(bias_ih[:2*H] + bias_hh[:2*H])
            cell.W_h_rz.weight.copy_(weight_hh[:2*H])

            # n gate (last H)
            cell.W_i_n.weight.copy_(weight_ih[2*H:])
            cell.W_i_n.bias.copy_(bias_ih[2*H:])
            cell.W_h_n.weight.copy_(weight_hh[2*H:])
            cell.W_h_n.bias.copy_(bias_hh[2*H:])


class PretrainedLSTMSentiment(nn.Module):
    """
    LSTM sentiment classifier that can load pretrained weights.

    This model is designed to:
    1. Be trainable on IMDB/SST sentiment datasets
    2. Have explicit Sigmoid/Tanh activations for TGL conversion
    3. Support loading pretrained weights from standard nn.LSTM
    """

    def __init__(self, vocab_size: int = 30522, embed_dim: int = 300,
                 hidden_size: int = 256, num_layers: int = 2, num_classes: int = 2,
                 dropout: float = 0.5, pretrained_embeddings: Optional[torch.Tensor] = None):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)
            self.embedding.weight.requires_grad = False

        self.embed_dropout = nn.Dropout(dropout)

        # LSTM with explicit activations
        self.lstm = ExplicitLSTM(embed_dim, hidden_size, num_layers,
                                  batch_first=True, dropout=dropout)

        # Classification head
        self.fc = nn.Linear(hidden_size, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Token indices (batch, seq_len)
            lengths: Sequence lengths for packing (optional)
        Returns:
            logits: (batch, num_classes)
        """
        # Embed
        embedded = self.embed_dropout(self.embedding(x))

        # LSTM
        output, (h_n, c_n) = self.lstm(embedded)

        # Use last hidden state from top layer
        hidden = self.dropout(h_n[-1])

        # Classify
        return self.fc(hidden)

    @classmethod
    def from_pytorch_lstm(cls, pytorch_model: nn.Module,
                          lstm_attr: str = 'lstm',
                          fc_attr: str = 'fc') -> 'PretrainedLSTMSentiment':
        """
        Create from a model with nn.LSTM, converting to explicit activations.

        Args:
            pytorch_model: Model containing nn.LSTM
            lstm_attr: Attribute name of the LSTM layer
            fc_attr: Attribute name of the classifier layer
        """
        pytorch_lstm = getattr(pytorch_model, lstm_attr)

        # Create our model with same architecture
        model = cls(
            vocab_size=pytorch_model.embedding.num_embeddings,
            embed_dim=pytorch_model.embedding.embedding_dim,
            hidden_size=pytorch_lstm.hidden_size,
            num_layers=pytorch_lstm.num_layers,
            num_classes=getattr(pytorch_model, fc_attr).out_features,
        )

        # Copy embedding weights
        model.embedding.load_state_dict(pytorch_model.embedding.state_dict())

        # Convert LSTM weights
        convert_lstm_weights(pytorch_lstm, model.lstm)

        # Copy classifier weights
        model.fc.load_state_dict(getattr(pytorch_model, fc_attr).state_dict())

        return model


class PretrainedGRUSentiment(nn.Module):
    """GRU sentiment classifier with explicit activations."""

    def __init__(self, vocab_size: int = 30522, embed_dim: int = 300,
                 hidden_size: int = 256, num_layers: int = 2, num_classes: int = 2,
                 dropout: float = 0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embed_dropout = nn.Dropout(dropout)
        self.gru = ExplicitGRU(embed_dim, hidden_size, num_layers,
                                batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.embed_dropout(self.embedding(x))
        output, h_n = self.gru(embedded)
        hidden = self.dropout(h_n[-1])
        return self.fc(hidden)


if __name__ == '__main__':
    # Test custom LSTM/GRU
    print("="*60)
    print("Custom LSTM/GRU with Explicit Activations")
    print("="*60)

    # LSTM
    lstm = LSTMClassifier(num_layers=2)
    acts = count_activations(lstm)
    print(f"\nLSTM Classifier (2 layers):")
    print(f"  Sigmoid modules: {acts['Sigmoid']}")  # 3 per layer * 2 = 6
    print(f"  Tanh modules: {acts['Tanh']}")        # 2 per layer * 2 = 4

    # Test forward
    x = torch.randint(0, 100, (4, 32))  # batch=4, seq=32
    out = lstm(x)
    print(f"  Input: {x.shape} -> Output: {out.shape}")

    # GRU
    gru = GRUClassifier(num_layers=2)
    acts = count_activations(gru)
    print(f"\nGRU Classifier (2 layers):")
    print(f"  Sigmoid modules: {acts['Sigmoid']}")  # 2 per layer * 2 = 4
    print(f"  Tanh modules: {acts['Tanh']}")        # 1 per layer * 2 = 2

    out = gru(x)
    print(f"  Input: {x.shape} -> Output: {out.shape}")

    print("\nThese models have explicit nn.Sigmoid/nn.Tanh modules")
    print("that can be converted by TGL!")
