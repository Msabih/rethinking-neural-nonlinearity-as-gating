"""
Core Triton kernel for per-weight TGL (K=2).

All TGL layer wrappers (Linear, Conv2d, Conv1d, etc.) call this same kernel.
The kernel operates on 2D tensors [N, I] -> [N, O]; wrappers handle reshaping.

Features:
- Fused forward: base matmul (tensor cores) + gated correction in one pass
- Full backward: grad_x, grad_W1, grad_W2, grad_theta, grad_tau
- Memory-optimized: saves dW instead of W1+W2, derives grad_W2 = total - grad_W1
"""

import torch
import triton
import triton.language as tl


# Check if Triton is available
try:
    import triton
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_B': 32, 'BLOCK_O': 64, 'BLOCK_I': 32}),
        triton.Config({'BLOCK_B': 64, 'BLOCK_O': 32, 'BLOCK_I': 32}),
        triton.Config({'BLOCK_B': 32, 'BLOCK_O': 32, 'BLOCK_I': 64}),
        triton.Config({'BLOCK_B': 32, 'BLOCK_O': 32, 'BLOCK_I': 32}),
        triton.Config({'BLOCK_B': 16, 'BLOCK_O': 64, 'BLOCK_I': 64}),
    ],
    key=['B', 'O', 'I'],
)
@triton.jit
def _tgl_perweight_soft_fwd_kernel(
    x_ptr, W2_ptr, dW_ptr, theta_ptr, tau_ptr, y_ptr,
    B, O, I,
    stride_xb, stride_xi,
    stride_wo, stride_wi,
    stride_yb, stride_yo,
    BLOCK_B: tl.constexpr, BLOCK_O: tl.constexpr, BLOCK_I: tl.constexpr,
):
    """Per-weight TGL soft gate forward (K=2)."""
    pid_b = tl.program_id(0)
    pid_o = tl.program_id(1)

    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
    mask_b = offs_b < B
    mask_o = offs_o < O

    acc_base = tl.zeros((BLOCK_B, BLOCK_O), dtype=tl.float32)
    acc_corr = tl.zeros((BLOCK_B, BLOCK_O), dtype=tl.float32)

    for i_start in range(0, I, BLOCK_I):
        offs_i = i_start + tl.arange(0, BLOCK_I)
        mask_i = offs_i < I

        x_tile = tl.load(
            x_ptr + offs_b[:, None] * stride_xb + offs_i[None, :] * stride_xi,
            mask=mask_b[:, None] & mask_i[None, :], other=0.0)

        w2_tile = tl.load(
            W2_ptr + offs_o[:, None] * stride_wo + offs_i[None, :] * stride_wi,
            mask=mask_o[:, None] & mask_i[None, :], other=0.0)

        # Base: x @ W2^T via tl.dot -> tensor cores (TF32 precision)
        acc_base += tl.dot(x_tile, tl.trans(w2_tile))

        # Correction: process each column with mask instead of branch
        for ii in range(BLOCK_I):
            actual_i = i_start + ii
            safe = actual_i < I

            x_col_ptrs = x_ptr + offs_b * stride_xb + actual_i * stride_xi
            x_col = tl.load(x_col_ptrs, mask=mask_b & safe, other=0.0)

            th_col_ptrs = theta_ptr + offs_o * stride_wo + actual_i * stride_wi
            th_col = tl.load(th_col_ptrs, mask=mask_o & safe, other=0.0)

            tau_col_ptrs = tau_ptr + offs_o * stride_wo + actual_i * stride_wi
            tau_col = tl.load(tau_col_ptrs, mask=mask_o & safe, other=1.0)

            dw_col_ptrs = dW_ptr + offs_o * stride_wo + actual_i * stride_wi
            dw_col = tl.load(dw_col_ptrs, mask=mask_o & safe, other=0.0)

            # Soft gate
            g = tl.sigmoid(tau_col[None, :] * (x_col[:, None] - th_col[None, :]))
            acc_corr += g * dw_col[None, :] * x_col[:, None]

    y = acc_base + acc_corr
    y_ptrs = y_ptr + offs_b[:, None] * stride_yb + offs_o[None, :] * stride_yo
    tl.store(y_ptrs, y, mask=mask_b[:, None] & mask_o[None, :])


def tgl_perweight_soft_forward(x, W1, W2, theta, tau):
    """
    Triton per-weight TGL forward (soft gate, K=2).

    Args:
        x: Input [B, I]
        W1: Branch 1 weights [O, I]
        W2: Branch 2 weights [O, I]
        theta: Thresholds [O, I]
        tau: Temperature [O, I]

    Returns:
        y: Output [B, O]
        dW: W1 - W2 [O, I] (cached for backward to avoid saving both W1 and W2)
    """
    B, I = x.shape
    O = W1.shape[0]

    dW = W1 - W2
    y = torch.empty(B, O, device=x.device, dtype=x.dtype)

    grid = lambda meta: (triton.cdiv(B, meta['BLOCK_B']), triton.cdiv(O, meta['BLOCK_O']))

    _tgl_perweight_soft_fwd_kernel[grid](
        x, W2, dW, theta, tau, y,
        B, O, I,
        x.stride(0), x.stride(1),
        W2.stride(0), W2.stride(1),
        y.stride(0), y.stride(1),
    )
    return y, dW


# ============================================================================
# Backward kernels - TILED for performance
# Pattern: loop over reduction dim, load 1D, broadcast to 2D accumulator
# ============================================================================

@triton.autotune(
    configs=[
        triton.Config({'BLOCK_B': 32, 'BLOCK_I': 32, 'BLOCK_O': 32}),
        triton.Config({'BLOCK_B': 64, 'BLOCK_I': 32, 'BLOCK_O': 32}),
        triton.Config({'BLOCK_B': 32, 'BLOCK_I': 64, 'BLOCK_O': 32}),
    ],
    key=['B', 'I', 'O'],
)
@triton.jit
def _tgl_perweight_grad_x_kernel(
    grad_out_ptr, x_ptr, dW_ptr, theta_ptr, tau_ptr, W2_ptr, grad_x_ptr,
    B, O, I,
    stride_gb, stride_go,
    stride_xb, stride_xi,
    stride_wo, stride_wi,
    stride_gxb, stride_gxi,
    BLOCK_B: tl.constexpr, BLOCK_I: tl.constexpr, BLOCK_O: tl.constexpr,
):
    """
    Compute grad_x[b,i] = sum_o( W_eff[o,i] * grad[b,o] ) + gate_correction

    Grid: (B // BLOCK_B, I // BLOCK_I)
    Accumulator: [BLOCK_B, BLOCK_I]
    Loop over: O (reduction dimension)
    """
    pid_b = tl.program_id(0)
    pid_i = tl.program_id(1)

    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    mask_b = offs_b < B
    mask_i = offs_i < I

    # Load x_tile once: [BLOCK_B, BLOCK_I]
    x_ptrs = x_ptr + offs_b[:, None] * stride_xb + offs_i[None, :] * stride_xi
    x_tile = tl.load(x_ptrs, mask=mask_b[:, None] & mask_i[None, :], other=0.0)

    # Accumulators: [BLOCK_B, BLOCK_I]
    acc_base = tl.zeros((BLOCK_B, BLOCK_I), dtype=tl.float32)
    acc_corr = tl.zeros((BLOCK_B, BLOCK_I), dtype=tl.float32)

    # Loop over output dimension in blocks for tl.dot base
    for o_start in range(0, O, BLOCK_O):
        offs_o = o_start + tl.arange(0, BLOCK_O)
        mask_o = offs_o < O

        # Load grad_out tile: [BLOCK_B, BLOCK_O]
        grad_ptrs = grad_out_ptr + offs_b[:, None] * stride_gb + offs_o[None, :] * stride_go
        grad_tile = tl.load(grad_ptrs, mask=mask_b[:, None] & mask_o[None, :], other=0.0)

        # Load W2 tile: [BLOCK_O, BLOCK_I]
        w2_ptrs = W2_ptr + offs_o[:, None] * stride_wo + offs_i[None, :] * stride_wi
        w2_tile = tl.load(w2_ptrs, mask=mask_o[:, None] & mask_i[None, :], other=0.0)

        # Base: grad @ W2 via tl.dot -> tensor cores
        acc_base += tl.dot(grad_tile, w2_tile)

        # Correction: loop over o (reduction dim), load 1D, broadcast to 2D
        for oo in range(BLOCK_O):
            actual_o = o_start + oo
            safe_o = actual_o < O

            # Load 1D vectors
            grad_col = tl.load(grad_out_ptr + offs_b * stride_gb + actual_o * stride_go,
                              mask=mask_b & safe_o, other=0.0)  # [BLOCK_B]
            th_row = tl.load(theta_ptr + actual_o * stride_wo + offs_i * stride_wi,
                            mask=mask_i & safe_o, other=0.0)    # [BLOCK_I]
            tau_row = tl.load(tau_ptr + actual_o * stride_wo + offs_i * stride_wi,
                             mask=mask_i & safe_o, other=1.0)   # [BLOCK_I]
            dw_row = tl.load(dW_ptr + actual_o * stride_wo + offs_i * stride_wi,
                            mask=mask_i & safe_o, other=0.0)    # [BLOCK_I]

            # Gate: [BLOCK_B, BLOCK_I] via broadcast
            g = tl.sigmoid(tau_row[None, :] * (x_tile - th_row[None, :]))
            g_prime = g * (1.0 - g)

            # Correction part 1: W_eff contribution (W2 + g*dW instead of just W2)
            # acc_corr adds: grad * g * dW
            acc_corr += grad_col[:, None] * g * dw_row[None, :]

            # Correction part 2: gate gradient contribution
            # dy/dx also has x * dW * tau * g' term from d(g*x)/dx = g + x*g'
            # Full: grad * (W_eff + x * dW * tau * g')
            # Already have W_eff = W2 + g*dW in base + corr1
            # Need to add: grad * x * dW * tau * g'
            acc_corr += grad_col[:, None] * x_tile * dw_row[None, :] * tau_row[None, :] * g_prime

    # Store result
    result = acc_base + acc_corr
    grad_x_ptrs = grad_x_ptr + offs_b[:, None] * stride_gxb + offs_i[None, :] * stride_gxi
    tl.store(grad_x_ptrs, result, mask=mask_b[:, None] & mask_i[None, :])


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_B': 32, 'BLOCK_O': 32, 'BLOCK_I': 32}),
        triton.Config({'BLOCK_B': 64, 'BLOCK_O': 32, 'BLOCK_I': 32}),
        triton.Config({'BLOCK_B': 32, 'BLOCK_O': 64, 'BLOCK_I': 32}),
        triton.Config({'BLOCK_B': 32, 'BLOCK_O': 32, 'BLOCK_I': 64}),
    ],
    key=['B', 'O', 'I'],
)
@triton.jit
def _tgl_perweight_grad_W_kernel(
    grad_out_ptr, x_ptr, dW_ptr, theta_ptr, tau_ptr,
    grad_W1_ptr, grad_W2_ptr, grad_theta_ptr, grad_tau_ptr,
    B, O, I,
    stride_gb, stride_go,
    stride_xb, stride_xi,
    stride_wo, stride_wi,
    BLOCK_B: tl.constexpr, BLOCK_O: tl.constexpr, BLOCK_I: tl.constexpr,
):
    """
    V2: Tiled batch reduction for grad_W, grad_theta, grad_tau.

    Grid: (O // BLOCK_O, I // BLOCK_I)
    Accumulators: [BLOCK_O, BLOCK_I]
    Loop over: B in BLOCK_B tiles

    Also computes grad_theta and grad_tau using the same gate computation:
      grad_theta[o,i] = sum_b grad[b,o] * dW[o,i] * x[b,i] * (-tau[o,i]) * g'[b,o,i]
      grad_tau[o,i]   = sum_b grad[b,o] * dW[o,i] * x[b,i] * (x[b,i] - theta[o,i]) * g'[b,o,i]
    """
    pid_o = tl.program_id(0)
    pid_i = tl.program_id(1)

    offs_o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    mask_o = offs_o < O
    mask_i = offs_i < I

    # Load theta, tau, dW tiles (constant across B loop): [BLOCK_O, BLOCK_I]
    th_ptrs = theta_ptr + offs_o[:, None] * stride_wo + offs_i[None, :] * stride_wi
    theta_tile = tl.load(th_ptrs, mask=mask_o[:, None] & mask_i[None, :], other=0.0)

    tau_ptrs = tau_ptr + offs_o[:, None] * stride_wo + offs_i[None, :] * stride_wi
    tau_tile = tl.load(tau_ptrs, mask=mask_o[:, None] & mask_i[None, :], other=1.0)

    dw_ptrs = dW_ptr + offs_o[:, None] * stride_wo + offs_i[None, :] * stride_wi
    dW_tile = tl.load(dw_ptrs, mask=mask_o[:, None] & mask_i[None, :], other=0.0)

    # Accumulators: [BLOCK_O, BLOCK_I]
    acc_total = tl.zeros((BLOCK_O, BLOCK_I), dtype=tl.float32)
    acc_W1 = tl.zeros((BLOCK_O, BLOCK_I), dtype=tl.float32)
    acc_theta = tl.zeros((BLOCK_O, BLOCK_I), dtype=tl.float32)
    acc_tau = tl.zeros((BLOCK_O, BLOCK_I), dtype=tl.float32)

    # Tiled loop over batch dimension
    for b_start in range(0, B, BLOCK_B):
        offs_b = b_start + tl.arange(0, BLOCK_B)
        mask_b = offs_b < B

        # Load grad tile: [BLOCK_B, BLOCK_O]
        grad_ptrs = grad_out_ptr + offs_b[:, None] * stride_gb + offs_o[None, :] * stride_go
        grad_tile = tl.load(grad_ptrs, mask=mask_b[:, None] & mask_o[None, :], other=0.0)

        # Load x tile: [BLOCK_B, BLOCK_I]
        x_ptrs = x_ptr + offs_b[:, None] * stride_xb + offs_i[None, :] * stride_xi
        x_tile = tl.load(x_ptrs, mask=mask_b[:, None] & mask_i[None, :], other=0.0)

        # Total outer product: grad^T @ x -> [BLOCK_O, BLOCK_I] via tensor cores
        acc_total += tl.dot(tl.trans(grad_tile), x_tile)

        # Gated part: loop over batch within tile
        for bb in range(BLOCK_B):
            actual_b = b_start + bb
            safe_b = actual_b < B

            x_row = tl.load(x_ptr + actual_b * stride_xb + offs_i * stride_xi,
                           mask=mask_i & safe_b, other=0.0)      # [BLOCK_I]
            grad_row = tl.load(grad_out_ptr + actual_b * stride_gb + offs_o * stride_go,
                              mask=mask_o & safe_b, other=0.0)   # [BLOCK_O]

            # Gate and gate derivative: [BLOCK_O, BLOCK_I]
            g = tl.sigmoid(tau_tile * (x_row[None, :] - theta_tile))
            g_prime = g * (1.0 - g)

            # Common term: grad[b,o] * dW[o,i] * x[b,i] * g'
            gx = grad_row[:, None] * x_row[None, :]
            common = grad_row[:, None] * dW_tile * x_row[None, :] * g_prime

            acc_W1 += g * gx
            # grad_theta = sum_b -tau * common
            acc_theta += common  # multiply by -tau after loop
            # grad_tau = sum_b (x - theta) * common
            acc_tau += common * (x_row[None, :] - theta_tile)

    # Finalize
    acc_W2 = acc_total - acc_W1
    acc_theta = -tau_tile * acc_theta

    # Store results
    gw1_ptrs = grad_W1_ptr + offs_o[:, None] * stride_wo + offs_i[None, :] * stride_wi
    tl.store(gw1_ptrs, acc_W1, mask=mask_o[:, None] & mask_i[None, :])

    gw2_ptrs = grad_W2_ptr + offs_o[:, None] * stride_wo + offs_i[None, :] * stride_wi
    tl.store(gw2_ptrs, acc_W2, mask=mask_o[:, None] & mask_i[None, :])

    gth_ptrs = grad_theta_ptr + offs_o[:, None] * stride_wo + offs_i[None, :] * stride_wi
    tl.store(gth_ptrs, acc_theta, mask=mask_o[:, None] & mask_i[None, :])

    gtau_ptrs = grad_tau_ptr + offs_o[:, None] * stride_wo + offs_i[None, :] * stride_wi
    tl.store(gtau_ptrs, acc_tau, mask=mask_o[:, None] & mask_i[None, :])


def tgl_perweight_soft_backward(grad_output, x, dW, W2, theta, tau):
    """
    V2 Triton backward pass for per-weight TGL.

    Takes dW directly (not W1) — avoids recomputation since we cache it from forward.

    Returns:
        grad_x, grad_W1, grad_W2, grad_theta, grad_tau
    """
    B, I = x.shape
    O = W2.shape[0]

    grad_x = torch.empty_like(x)
    grad_W1 = torch.empty_like(W2)
    grad_W2 = torch.empty_like(W2)
    grad_theta = torch.empty_like(theta)
    grad_tau = torch.empty_like(tau)

    # Grad x kernel: grid (B // BLOCK_B, I // BLOCK_I)
    grid_x = lambda meta: (triton.cdiv(B, meta['BLOCK_B']), triton.cdiv(I, meta['BLOCK_I']))
    _tgl_perweight_grad_x_kernel[grid_x](
        grad_output, x, dW, theta, tau, W2, grad_x,
        B, O, I,
        grad_output.stride(0), grad_output.stride(1),
        x.stride(0), x.stride(1),
        W2.stride(0), W2.stride(1),
        grad_x.stride(0), grad_x.stride(1),
    )

    # Grad W + theta + tau kernel: grid (O // BLOCK_O, I // BLOCK_I)
    grid_W = lambda meta: (triton.cdiv(O, meta['BLOCK_O']), triton.cdiv(I, meta['BLOCK_I']))
    _tgl_perweight_grad_W_kernel[grid_W](
        grad_output, x, dW, theta, tau,
        grad_W1, grad_W2, grad_theta, grad_tau,
        B, O, I,
        grad_output.stride(0), grad_output.stride(1),
        x.stride(0), x.stride(1),
        W2.stride(0), W2.stride(1),
    )

    return grad_x, grad_W1, grad_W2, grad_theta, grad_tau


class TGLPerWeightFunction(torch.autograd.Function):
    """
    V2 Autograd function: saves dW instead of W1+W2 (saves O*I floats in memory).
    Computes gradients for all 5 inputs (x, W1, W2, theta, tau).
    """

    @staticmethod
    def forward(ctx, x, W1, W2, theta, tau):
        y, dW = tgl_perweight_soft_forward(x, W1, W2, theta, tau)
        # Save dW instead of W1 — one [O,I] tensor instead of two
        ctx.save_for_backward(x, dW, W2, theta, tau)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        x, dW, W2, theta, tau = ctx.saved_tensors
        grad_x, grad_W1, grad_W2, grad_theta, grad_tau = tgl_perweight_soft_backward(
            grad_output.contiguous(), x, dW, W2, theta, tau)
        return grad_x, grad_W1, grad_W2, grad_theta, grad_tau


def tgl_perweight_soft(x, W1, W2, theta, tau):
    """
    Per-weight TGL forward+backward with Triton acceleration.

    Use this in place of the PyTorch element-wise implementation.
    """
    if HAS_TRITON and x.is_cuda:
        return TGLPerWeightFunction.apply(x, W1, W2, theta, tau)
    else:
        # Fallback to PyTorch
        x_exp = x.unsqueeze(1)
        g = torch.sigmoid(tau.unsqueeze(0) * (x_exp - theta.unsqueeze(0)))
        W_eff = g * W1.unsqueeze(0) + (1 - g) * W2.unsqueeze(0)
        return (W_eff * x_exp).sum(-1)
