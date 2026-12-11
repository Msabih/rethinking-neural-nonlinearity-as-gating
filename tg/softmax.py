"""Softmax as threshold gating (paper Eq. 11).

softmax(z)_i = sigmoid(z_i - LSE(z_{-i})),  with  LSE(z_{-i}) = log sum_{j != i} exp(z_j):
each output is a sigmoid gate on its own logit with a data-dependent threshold
theta_i = LSE(z_{-i}). The identity is exact, so a pretrained Transformer can run
with every attention softmax in TG form and unchanged perplexity (Tables 6 and 7).

    import tg.softmax
    with tg.softmax.patch_softmax():      # every F.softmax / torch.softmax call inside
        logits = model(input_ids).logits  # runs as sigmoid(z_i - LSE(z_{-i}))
"""
import contextlib

import torch
import torch.nn.functional as F

__all__ = ["lse_theta_softmax", "patch_softmax"]


def lse_theta_softmax(input, dim=-1, _stacklevel=3, dtype=None):
    """Drop-in replacement for F.softmax returning sigmoid(z_i - LSE(z_{-i})).

    Numerically stable form: LSE(z_{-i}) = LSE(z) + log(1 - softmax(z)_i).
    """
    if dtype is not None:
        input = input.to(dtype)
    lse = torch.logsumexp(input, dim=dim, keepdim=True)
    p = torch.exp(input - lse)
    # When p -> 1, log1p(-p) -> -inf and the sigmoid -> 1, the correct limit.
    theta = lse + torch.log1p(-p.clamp(max=1.0 - 1e-12))   # = LSE(z_{-i})
    return torch.sigmoid(input - theta)


@contextlib.contextmanager
def patch_softmax():
    """Route F.softmax and torch.softmax through lse_theta_softmax inside the block.

    For Hugging Face models, load them with attn_implementation="eager" so attention
    calls F.softmax (fused SDPA kernels bypass it).
    """
    orig_f, orig_t = F.softmax, torch.softmax
    F.softmax = torch.softmax = lse_theta_softmax
    try:
        yield
    finally:
        F.softmax, torch.softmax = orig_f, orig_t
