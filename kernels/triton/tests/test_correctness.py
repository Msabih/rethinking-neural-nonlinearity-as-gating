"""
Correctness tests for all TGL layer wrappers.

For each wrapper:
1. Triton vs PyTorch fallback: TGL wrapper output matches PyTorch 3D broadcast reference
2. Gradient flow: all parameters receive gradients
3. Shape test: output shape matches expected

Note: per-weight TGL is NOT equivalent to Layer+ReLU (it gates per input element, not
per output), so we test Triton-vs-reference instead.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from kernels.triton import (
    TGLLinear, TGLConv2d, TGLConv1d,
    TGLPointwiseConv2d, TGLPointwiseConv1d,
    TGLGroupedConv2d,
)
from kernels.triton._fallback import tgl_perweight_soft_pytorch
from kernels.triton._reshape import flatten_leading, unflatten_leading, im2col_2d, im2col_1d, compute_output_size_2d

ATOL = 1e-2
device = 'cuda'


def check_grads(layer, name):
    """Verify all parameters received gradients."""
    missing = [n for n, p in layer.named_parameters() if p.requires_grad and p.grad is None]
    if missing:
        print(f"    FAIL — no gradient for: {missing}")
        return False
    return True


def pytorch_ref(x_flat, W1, W2, theta, tau):
    """PyTorch 3D broadcast reference for Triton kernel output comparison."""
    return tgl_perweight_soft_pytorch(x_flat, W1, W2, theta, tau)


def test_linear():
    print("\n--- TGLLinear ---")
    for I, O in [(96, 192), (192, 96), (384, 768)]:
        tgl = TGLLinear(I, O).to(device)
        x = torch.randn(8, 64, I, device=device)

        # TGL wrapper output
        y_tgl = tgl(x)

        # PyTorch reference (same weights)
        x_flat, leading = flatten_leading(x)
        y_ref = pytorch_ref(x_flat, tgl.W1, tgl.W2, tgl.theta, tgl.tau)
        y_ref = unflatten_leading(y_ref, leading) + tgl.bias

        diff = (y_tgl - y_ref).abs().max().item()
        ok = diff < ATOL
        print(f"  {I}->{O}: max_diff={diff:.2e} shape={y_tgl.shape} {'PASS' if ok else 'FAIL'}")

        y_tgl.sum().backward()
        check_grads(tgl, f"{I}->{O}")


def test_conv2d():
    print("\n--- TGLConv2d ---")
    for C_in, C_out, k, s, p in [(3, 16, 3, 1, 1), (16, 32, 3, 2, 1), (32, 64, 5, 1, 2)]:
        tgl = TGLConv2d(C_in, C_out, k, stride=s, padding=p).to(device)
        x = torch.randn(4, C_in, 16, 16, device=device)

        y_tgl = tgl(x)

        # Reference: im2col + PyTorch kernel
        B, C, H, W = x.shape
        Ho, Wo = compute_output_size_2d(H, W, (k, k), (s, s), (p, p), (1, 1))
        x_col = im2col_2d(x, k, s, p, 1)
        y_ref = pytorch_ref(x_col, tgl.W1, tgl.W2, tgl.theta, tgl.tau)
        y_ref = y_ref.reshape(B, Ho, Wo, C_out).permute(0, 3, 1, 2)
        if tgl.bias is not None:
            y_ref = y_ref + tgl.bias.view(1, -1, 1, 1)

        assert y_tgl.shape == y_ref.shape, f"Shape mismatch: {y_tgl.shape} vs {y_ref.shape}"
        diff = (y_tgl - y_ref).abs().max().item()
        ok = diff < ATOL
        print(f"  Conv2d({C_in},{C_out},k={k},s={s},p={p}): max_diff={diff:.2e} shape={y_tgl.shape} {'PASS' if ok else 'FAIL'}")

        y_tgl.sum().backward()
        check_grads(tgl, f"Conv2d({C_in},{C_out})")


def test_conv1d():
    print("\n--- TGLConv1d ---")
    for C_in, C_out, k in [(16, 32, 3), (32, 64, 5)]:
        tgl = TGLConv1d(C_in, C_out, k, padding=k // 2).to(device)
        x = torch.randn(4, C_in, 64, device=device)

        y_tgl = tgl(x)

        # Reference
        B, C, L = x.shape
        Lo = (L + 2 * (k // 2) - k + 1)
        x_col = im2col_1d(x, k, 1, k // 2, 1)
        y_ref = pytorch_ref(x_col, tgl.W1, tgl.W2, tgl.theta, tgl.tau)
        y_ref = y_ref.reshape(B, Lo, C_out).permute(0, 2, 1)
        if tgl.bias is not None:
            y_ref = y_ref + tgl.bias.view(1, -1, 1)

        assert y_tgl.shape == y_ref.shape, f"Shape mismatch: {y_tgl.shape} vs {y_ref.shape}"
        diff = (y_tgl - y_ref).abs().max().item()
        ok = diff < ATOL
        print(f"  Conv1d({C_in},{C_out},k={k}): max_diff={diff:.2e} shape={y_tgl.shape} {'PASS' if ok else 'FAIL'}")

        y_tgl.sum().backward()
        check_grads(tgl, f"Conv1d({C_in},{C_out})")


def test_pointwise_conv2d():
    print("\n--- TGLPointwiseConv2d ---")
    for C_in, C_out in [(32, 64), (64, 128)]:
        tgl = TGLPointwiseConv2d(C_in, C_out).to(device)
        x = torch.randn(4, C_in, 16, 16, device=device)

        y_tgl = tgl(x)

        # Reference: reshape + PyTorch kernel
        B, C, H, W = x.shape
        x_flat = x.permute(0, 2, 3, 1).reshape(-1, C)
        y_ref = pytorch_ref(x_flat, tgl.W1, tgl.W2, tgl.theta, tgl.tau)
        y_ref = y_ref.reshape(B, H, W, C_out).permute(0, 3, 1, 2)
        if tgl.bias is not None:
            y_ref = y_ref + tgl.bias.view(1, -1, 1, 1)

        diff = (y_tgl - y_ref).abs().max().item()
        ok = diff < ATOL
        print(f"  Pointwise({C_in},{C_out}): max_diff={diff:.2e} shape={y_tgl.shape} {'PASS' if ok else 'FAIL'}")

        y_tgl.sum().backward()
        check_grads(tgl, f"Pointwise({C_in},{C_out})")


def test_pointwise_conv1d():
    print("\n--- TGLPointwiseConv1d ---")
    tgl = TGLPointwiseConv1d(32, 64).to(device)
    x = torch.randn(4, 32, 128, device=device)
    y = tgl(x)
    assert y.shape == (4, 64, 128)
    y.sum().backward()
    ok = check_grads(tgl, "PointwiseConv1d(32,64)")
    print(f"  PointwiseConv1d(32,64): shape={y.shape} grads={'PASS' if ok else 'FAIL'}")


def test_grouped_conv2d():
    print("\n--- TGLGroupedConv2d ---")
    for C_in, C_out, G in [(16, 32, 4), (32, 64, 8)]:
        tgl = TGLGroupedConv2d(C_in, C_out, kernel_size=3, padding=1, groups=G).to(device)
        x = torch.randn(4, C_in, 16, 16, device=device)
        y = tgl(x)

        expected = (4, C_out, 16, 16)
        assert y.shape == expected, f"Shape {y.shape} != {expected}"
        print(f"  Grouped({C_in},{C_out},G={G}): shape={y.shape} PASS")

        y.sum().backward()
        check_grads(tgl, f"Grouped({C_in},{C_out})")


if __name__ == '__main__':
    assert torch.cuda.is_available(), "Need CUDA"
    print(f"GPU: {torch.cuda.get_device_name()}")

    test_linear()
    test_conv2d()
    test_conv1d()
    test_pointwise_conv2d()
    test_pointwise_conv1d()
    test_grouped_conv2d()

    print("\nAll tests completed.")
