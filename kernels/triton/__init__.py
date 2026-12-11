"""
kernels.triton — Universal TGL layer wrappers backed by a single Triton kernel.

One kernel, many wrappers. The core kernel operates on 2D [N, I] -> [N, O];
each wrapper handles reshaping for its layer type.

For LSTM, see tgl_lstm_train.py — exposes forward+backward via
torch.autograd.Function (use for both training and eval). Used by Fig.
3(c) — DeepSpeech2 + AN4.

Usage:
    from kernels.triton import TGLLinear, TGLConv2d, TGLPointwiseConv2d
    layer = TGLLinear(256, 512)
    tgl   = TGLConv2d.from_conv2d_activation(conv, 'relu', tau=100)
"""

try:  # Triton is optional: without it (or without a GPU) the library uses PyTorch paths.
    import triton  # noqa: F401
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

if HAS_TRITON:
    from .kernel import TGLPerWeightFunction, tgl_perweight_soft
    from .linear import TGLLinear
    from .conv2d import TGLConv2d
    from .conv1d import TGLConv1d
    from .pointwise_conv import TGLPointwiseConv2d, TGLPointwiseConv1d
    from .grouped_conv import TGLGroupedConv2d
    from .layer import TGLLayer
else:
    from ._fallback import tgl_perweight_soft_pytorch as tgl_perweight_soft
    TGLPerWeightFunction = None
    TGLLayer = TGLLinear = TGLConv2d = TGLConv1d = None
    TGLPointwiseConv2d = TGLPointwiseConv1d = TGLGroupedConv2d = None

__all__ = [
    'TGLLayer',
    'TGLLinear',
    'TGLConv2d',
    'TGLConv1d',
    'TGLPointwiseConv2d',
    'TGLPointwiseConv1d',
    'TGLGroupedConv2d',
    'TGLPerWeightFunction',
    'tgl_perweight_soft',
    'HAS_TRITON',
]
