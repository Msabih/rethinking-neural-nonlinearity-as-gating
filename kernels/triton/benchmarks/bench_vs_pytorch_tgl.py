"""
Benchmark: Triton TGL wrappers vs naive PyTorch per-weight TGL (3D broadcast).

The fair comparison: both compute the SAME TGL operation,
Triton does it with fused kernels, PyTorch materializes [B, O, I] intermediates.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from kernels.triton import TGLLinear, TGLConv2d, TGLConv1d, TGLPointwiseConv2d
from kernels.triton._fallback import tgl_perweight_soft_pytorch
from kernels.triton._reshape import im2col_2d, im2col_1d, compute_output_size_2d

device = 'cuda'


def bench(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000


def peak_mem(fn, iters=3):
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 1024**2


def report(name, t_pt, t_tr, m_pt, m_tr):
    sp = t_pt / t_tr if t_tr > 0 else float('inf')
    ms = m_pt - m_tr
    oom = "OOM" if m_pt == float('inf') else f"{m_pt:.0f}MB"
    print(f"  {name:<40} PT:{t_pt:8.2f}ms  Triton:{t_tr:8.2f}ms  "
          f"speedup:{sp:6.1f}x  mem_PT:{oom:>8}  mem_Triton:{m_tr:.0f}MB")
    return sp, m_pt, m_tr


def safe_bench_mem(fn, label):
    """Benchmark with OOM protection."""
    try:
        t = bench(fn)
        m = peak_mem(fn)
        return t, m
    except RuntimeError as e:
        if "out of memory" in str(e):
            torch.cuda.empty_cache()
            return float('inf'), float('inf')
        raise


# ============================================================================
# Linear
# ============================================================================
def bench_linear():
    print("\n=== TGLLinear vs PyTorch TGL ===")
    results = []

    for B, I, O in [(512, 384, 384), (1024, 768, 768), (4096, 384, 384), (4096, 768, 768)]:
        tgl = TGLLinear(I, O, bias=False).to(device)

        def run_triton():
            x = torch.randn(B, I, device=device, requires_grad=True)
            y = tgl(x)
            y.sum().backward()

        def run_pytorch():
            x = torch.randn(B, I, device=device, requires_grad=True)
            y = tgl_perweight_soft_pytorch(x, tgl.W1, tgl.W2, tgl.theta, tgl.tau)
            y.sum().backward()

        t_tr, m_tr = safe_bench_mem(run_triton, "triton")
        t_pt, m_pt = safe_bench_mem(run_pytorch, "pytorch")
        sp, _, _ = report(f"Linear({I},{O}) B={B}", t_pt, t_tr, m_pt, m_tr)
        results.append(("Linear", f"{I}->{O} B={B}", sp, m_pt, m_tr))

    return results


# ============================================================================
# Conv2d
# ============================================================================
def bench_conv2d():
    print("\n=== TGLConv2d vs PyTorch TGL ===")
    results = []

    for B, Ci, Co, H, k in [(16, 64, 128, 32, 3), (8, 128, 256, 16, 3), (4, 256, 512, 8, 3)]:
        tgl = TGLConv2d(Ci, Co, k, padding=k//2, bias=False).to(device)
        Ho, Wo = compute_output_size_2d(H, H, (k,k), (1,1), (k//2,k//2), (1,1))

        def run_triton(B=B, Ci=Ci, H=H):
            x = torch.randn(B, Ci, H, H, device=device, requires_grad=True)
            y = tgl(x)
            y.sum().backward()

        def run_pytorch(B=B, Ci=Ci, H=H, Ho=Ho, Wo=Wo, Co=Co):
            x = torch.randn(B, Ci, H, H, device=device, requires_grad=True)
            x_col = im2col_2d(x, k, 1, k//2, 1)
            y_flat = tgl_perweight_soft_pytorch(x_col, tgl.W1, tgl.W2, tgl.theta, tgl.tau)
            y = y_flat.reshape(B, Ho, Wo, Co).permute(0,3,1,2)
            y.sum().backward()

        t_tr, m_tr = safe_bench_mem(run_triton, "triton")
        t_pt, m_pt = safe_bench_mem(run_pytorch, "pytorch")
        sp, _, _ = report(f"Conv2d({Ci},{Co},k={k}) {H}x{H} B={B}", t_pt, t_tr, m_pt, m_tr)
        results.append(("Conv2d", f"{Ci}->{Co} k={k} {H}x{H} B={B}", sp, m_pt, m_tr))

    return results


# ============================================================================
# Conv1d
# ============================================================================
def bench_conv1d():
    print("\n=== TGLConv1d vs PyTorch TGL ===")
    results = []

    for B, Ci, Co, L, k in [(32, 64, 128, 256, 3), (16, 128, 256, 128, 5)]:
        tgl = TGLConv1d(Ci, Co, k, padding=k//2, bias=False).to(device)

        def run_triton(B=B, Ci=Ci, L=L):
            x = torch.randn(B, Ci, L, device=device, requires_grad=True)
            y = tgl(x)
            y.sum().backward()

        def run_pytorch(B=B, Ci=Ci, L=L, Co=Co):
            x = torch.randn(B, Ci, L, device=device, requires_grad=True)
            x_col = im2col_1d(x, k, 1, k//2, 1)
            y_flat = tgl_perweight_soft_pytorch(x_col, tgl.W1, tgl.W2, tgl.theta, tgl.tau)
            Lo = L  # same-padding
            y = y_flat.reshape(B, Lo, Co).permute(0,2,1)
            y.sum().backward()

        t_tr, m_tr = safe_bench_mem(run_triton, "triton")
        t_pt, m_pt = safe_bench_mem(run_pytorch, "pytorch")
        sp, _, _ = report(f"Conv1d({Ci},{Co},k={k}) L={L} B={B}", t_pt, t_tr, m_pt, m_tr)
        results.append(("Conv1d", f"{Ci}->{Co} k={k} L={L} B={B}", sp, m_pt, m_tr))

    return results


# ============================================================================
# Pointwise
# ============================================================================
def bench_pointwise():
    print("\n=== TGLPointwiseConv2d vs PyTorch TGL ===")
    results = []

    for B, Ci, Co, H in [(32, 64, 128, 32), (16, 128, 256, 16), (8, 256, 512, 8)]:
        tgl = TGLPointwiseConv2d(Ci, Co, bias=False).to(device)

        def run_triton(B=B, Ci=Ci, H=H):
            x = torch.randn(B, Ci, H, H, device=device, requires_grad=True)
            y = tgl(x)
            y.sum().backward()

        def run_pytorch(B=B, Ci=Ci, Co=Co, H=H):
            x = torch.randn(B, Ci, H, H, device=device, requires_grad=True)
            x_flat = x.permute(0,2,3,1).reshape(-1, Ci)
            y_flat = tgl_perweight_soft_pytorch(x_flat, tgl.W1, tgl.W2, tgl.theta, tgl.tau)
            y = y_flat.reshape(B, H, H, Co).permute(0,3,1,2)
            y.sum().backward()

        t_tr, m_tr = safe_bench_mem(run_triton, "triton")
        t_pt, m_pt = safe_bench_mem(run_pytorch, "pytorch")
        sp, _, _ = report(f"Pointwise({Ci},{Co}) {H}x{H} B={B}", t_pt, t_tr, m_pt, m_tr)
        results.append(("Pointwise", f"{Ci}->{Co} {H}x{H} B={B}", sp, m_pt, m_tr))

    return results


# ============================================================================
# Summary table
# ============================================================================
def print_summary(all_results):
    print("\n" + "=" * 75)
    print("SUMMARY: Triton TGL vs PyTorch TGL (fwd+bwd)")
    print("=" * 75)
    print(f"{'Layer':<12} {'Config':<30} {'Speedup':>8} {'PT mem':>10} {'Triton mem':>10}")
    print("-" * 75)
    for layer, config, sp, m_pt, m_tr in all_results:
        m_pt_s = "OOM" if m_pt == float('inf') else f"{m_pt:.0f}MB"
        sp_s = "OOM->OK" if sp == float('inf') else f"{sp:.1f}x"
        print(f"{layer:<12} {config:<30} {sp_s:>8} {m_pt_s:>10} {m_tr:.0f}MB")


if __name__ == '__main__':
    assert torch.cuda.is_available()
    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    all_results = []
    all_results += bench_linear()
    all_results += bench_conv2d()
    all_results += bench_conv1d()
    all_results += bench_pointwise()
    print_summary(all_results)
