"""
Benchmark all TGL wrappers vs their nn.Module + ReLU equivalents.
Measures: forward time, backward time, peak memory.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from kernels.triton import (
    TGLLinear, TGLConv2d, TGLConv1d,
    TGLPointwiseConv2d,
)

device = 'cuda'


def benchmark_fn(fn, warmup=15, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters * 1000


def measure_peak_mem(fn, iters=3):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    return (peak - base) / 1024**2


def bench_layer(name, baseline_fn, tgl_fn):
    """Benchmark a baseline vs TGL function pair."""
    t_base = benchmark_fn(baseline_fn)
    t_tgl = benchmark_fn(tgl_fn)
    m_base = measure_peak_mem(baseline_fn)
    m_tgl = measure_peak_mem(tgl_fn)

    speedup = t_base / t_tgl if t_tgl > 0 else float('inf')
    mem_saved = m_base - m_tgl

    print(f"  {name:<35} base:{t_base:7.2f}ms  tgl:{t_tgl:7.2f}ms  "
          f"speedup:{speedup:5.2f}x  mem_base:{m_base:7.1f}MB  mem_tgl:{m_tgl:7.1f}MB  "
          f"saved:{mem_saved:+.1f}MB")


def bench_linear():
    print("\n=== TGLLinear ===")
    for B, I, O in [(512, 384, 384), (1024, 768, 768), (4096, 384, 384)]:
        linear = nn.Linear(I, O).to(device)
        tgl = TGLLinear.from_linear_activation(linear, 'relu', tau=100).to(device)

        def run_base():
            x = torch.randn(B, I, device=device, requires_grad=True)
            y = F.relu(linear(x))
            y.sum().backward()

        def run_tgl():
            x = torch.randn(B, I, device=device, requires_grad=True)
            y = tgl(x)
            y.sum().backward()

        bench_layer(f"Linear({I},{O}) B={B}", run_base, run_tgl)


def bench_conv2d():
    print("\n=== TGLConv2d ===")
    for B, C_in, C_out, H in [(32, 64, 128, 32), (16, 128, 256, 16), (8, 256, 512, 8)]:
        conv = nn.Conv2d(C_in, C_out, 3, padding=1).to(device)
        tgl = TGLConv2d.from_conv2d_activation(conv, 'relu', tau=100).to(device)

        def run_base(B=B, C_in=C_in, H=H):
            x = torch.randn(B, C_in, H, H, device=device, requires_grad=True)
            y = F.relu(conv(x))
            y.sum().backward()

        def run_tgl(B=B, C_in=C_in, H=H):
            x = torch.randn(B, C_in, H, H, device=device, requires_grad=True)
            y = tgl(x)
            y.sum().backward()

        bench_layer(f"Conv2d({C_in},{C_out},3) {H}x{H} B={B}", run_base, run_tgl)


def bench_conv1d():
    print("\n=== TGLConv1d ===")
    for B, C_in, C_out, L in [(32, 64, 128, 256), (16, 128, 256, 128)]:
        conv = nn.Conv1d(C_in, C_out, 3, padding=1).to(device)
        tgl = TGLConv1d.from_conv1d_activation(conv, 'relu', tau=100).to(device)

        def run_base(B=B, C_in=C_in, L=L):
            x = torch.randn(B, C_in, L, device=device, requires_grad=True)
            y = F.relu(conv(x))
            y.sum().backward()

        def run_tgl(B=B, C_in=C_in, L=L):
            x = torch.randn(B, C_in, L, device=device, requires_grad=True)
            y = tgl(x)
            y.sum().backward()

        bench_layer(f"Conv1d({C_in},{C_out},3) L={L} B={B}", run_base, run_tgl)


def bench_pointwise():
    print("\n=== TGLPointwiseConv2d ===")
    for B, C_in, C_out, H in [(32, 64, 128, 32), (16, 128, 256, 16)]:
        conv = nn.Conv2d(C_in, C_out, 1).to(device)
        tgl = TGLPointwiseConv2d.from_conv2d_activation(conv, 'relu', tau=100).to(device)

        def run_base(B=B, C_in=C_in, H=H):
            x = torch.randn(B, C_in, H, H, device=device, requires_grad=True)
            y = F.relu(conv(x))
            y.sum().backward()

        def run_tgl(B=B, C_in=C_in, H=H):
            x = torch.randn(B, C_in, H, H, device=device, requires_grad=True)
            y = tgl(x)
            y.sum().backward()

        bench_layer(f"Pointwise({C_in},{C_out}) {H}x{H} B={B}", run_base, run_tgl)


if __name__ == '__main__':
    assert torch.cuda.is_available()
    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    bench_linear()
    bench_conv2d()
    bench_conv1d()
    bench_pointwise()
