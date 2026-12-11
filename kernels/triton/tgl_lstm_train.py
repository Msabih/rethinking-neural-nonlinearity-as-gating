"""TGL-LSTM training kernel: Triton fwd + custom BPTT bwd.

Used by Fig. 3(c) — DeepSpeech2 + AN4. See
experiments/fig3c_ds2_an4/tgl_batch_lstm.py for the wrapper. Forward and
backward both go through this file (eval = forward without saving).

Forward: one big x@W_ih GEMM, then Python T-loop with per-step h@W_hh (cuBLAS)
         + Triton fused gates+state update.
Backward: Python T-loop (reverse) with Triton fused gate-bwd kernel + cuBLAS
          dgh@W_hh for recurrence. Post-loop big GEMMs for weight grads.

LSTM math:
    pre = gi + gh   (gi precomputed for all T; gh per-step)
    i = σ(τ_i (pre_i − θ_i))
    f = σ(τ_f (pre_f − θ_f))
    g = 2σ(τ_g (pre_g − θ_g)) − 1
    o = σ(τ_o (pre_o − θ_o))
    c' = f·c + i·g
    sig_c = σ(τ_c (c' − θ_c))
    h' = o · (2·sig_c − 1)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ── Triton forward step kernel ──────────────────────────────────────────────

@triton.jit
def _tgl_lstm_gate_fwd_kernel(
    gi_i_ptr, gi_f_ptr, gi_g_ptr, gi_o_ptr,
    gh_i_ptr, gh_f_ptr, gh_g_ptr, gh_o_ptr,
    c_prev_ptr,
    theta_i_ptr, tau_i_ptr, theta_f_ptr, tau_f_ptr,
    theta_g_ptr, tau_g_ptr, theta_o_ptr, tau_o_ptr,
    theta_c_ptr, tau_c_ptr,
    h_out_ptr, c_out_ptr,
    sig_i_ptr, sig_f_ptr, sig_g_ptr, sig_o_ptr, sig_c_ptr,
    B, H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    b = tl.program_id(0)
    hb = tl.program_id(1)
    h_off = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = h_off < H
    bh = b * H + h_off

    gi_i = tl.load(gi_i_ptr + bh, mask=mask, other=0.0)
    gi_f = tl.load(gi_f_ptr + bh, mask=mask, other=0.0)
    gi_g = tl.load(gi_g_ptr + bh, mask=mask, other=0.0)
    gi_o = tl.load(gi_o_ptr + bh, mask=mask, other=0.0)
    gh_i = tl.load(gh_i_ptr + bh, mask=mask, other=0.0)
    gh_f = tl.load(gh_f_ptr + bh, mask=mask, other=0.0)
    gh_g = tl.load(gh_g_ptr + bh, mask=mask, other=0.0)
    gh_o = tl.load(gh_o_ptr + bh, mask=mask, other=0.0)
    c_prev = tl.load(c_prev_ptr + bh, mask=mask, other=0.0)

    ti = tl.load(tau_i_ptr + h_off, mask=mask, other=1.0)
    tf = tl.load(tau_f_ptr + h_off, mask=mask, other=1.0)
    tg = tl.load(tau_g_ptr + h_off, mask=mask, other=1.0)
    to = tl.load(tau_o_ptr + h_off, mask=mask, other=1.0)
    tc = tl.load(tau_c_ptr + h_off, mask=mask, other=1.0)
    qi = tl.load(theta_i_ptr + h_off, mask=mask, other=0.0)
    qf = tl.load(theta_f_ptr + h_off, mask=mask, other=0.0)
    qg = tl.load(theta_g_ptr + h_off, mask=mask, other=0.0)
    qo = tl.load(theta_o_ptr + h_off, mask=mask, other=0.0)
    qc = tl.load(theta_c_ptr + h_off, mask=mask, other=0.0)

    si = tl.sigmoid(ti * (gi_i + gh_i - qi))
    sf = tl.sigmoid(tf * (gi_f + gh_f - qf))
    sg = tl.sigmoid(tg * (gi_g + gh_g - qg))
    so = tl.sigmoid(to * (gi_o + gh_o - qo))
    g_act = 2.0 * sg - 1.0
    c_new = sf * c_prev + si * g_act
    sc = tl.sigmoid(tc * (c_new - qc))
    h_new = so * (2.0 * sc - 1.0)

    tl.store(h_out_ptr + bh, h_new, mask=mask)
    tl.store(c_out_ptr + bh, c_new, mask=mask)
    tl.store(sig_i_ptr + bh, si, mask=mask)
    tl.store(sig_f_ptr + bh, sf, mask=mask)
    tl.store(sig_g_ptr + bh, sg, mask=mask)
    tl.store(sig_o_ptr + bh, so, mask=mask)
    tl.store(sig_c_ptr + bh, sc, mask=mask)


def _tgl_lstm_gate_fwd(gi_i, gi_f, gi_g, gi_o, gh_i, gh_f, gh_g, gh_o, c_prev,
                       theta_i, tau_i, theta_f, tau_f, theta_g, tau_g,
                       theta_o, tau_o, theta_c, tau_c):
    B, H = c_prev.shape
    h_new = torch.empty(B, H, device=c_prev.device, dtype=c_prev.dtype)
    c_new = torch.empty_like(h_new)
    si = torch.empty_like(h_new); sf = torch.empty_like(h_new)
    sg = torch.empty_like(h_new); so = torch.empty_like(h_new)
    sc = torch.empty_like(h_new)
    BLK = 128
    grid = (B, triton.cdiv(H, BLK))
    _tgl_lstm_gate_fwd_kernel[grid](
        gi_i, gi_f, gi_g, gi_o, gh_i, gh_f, gh_g, gh_o, c_prev,
        theta_i, tau_i, theta_f, tau_f, theta_g, tau_g,
        theta_o, tau_o, theta_c, tau_c,
        h_new, c_new, si, sf, sg, so, sc,
        B, H, BLOCK_H=BLK,
    )
    return h_new, c_new, si, sf, sg, so, sc


# ── Full-sequence forward ───────────────────────────────────────────────────

def tgl_lstm_forward(x, h0, c0, W_ih, W_hh, b_ih, b_hh,
                     theta_i, tau_i, theta_f, tau_f, theta_g, tau_g,
                     theta_o, tau_o, theta_c, tau_c,
                     save_for_backward=True):
    """
    Args:
        x:  [B, T, Din]
        h0: [B, H],  c0: [B, H]
        W_ih: [4H, Din], W_hh: [4H, H], b_ih, b_hh: [4H]
        theta/tau_{i,f,g,o,c}: [H]
    Returns:
        h_out: [B, T, H]
        saved: dict or None
    """
    B, T, _ = x.shape
    H = h0.shape[1]
    dev, dt = x.device, x.dtype

    x_tb = x.transpose(0, 1).contiguous()                    # [T, B, Din]
    gi_tb = F.linear(x_tb, W_ih, b_ih).contiguous()          # [T, B, 4H]
    gi_i = gi_tb[..., 0*H:1*H].contiguous()
    gi_f = gi_tb[..., 1*H:2*H].contiguous()
    gi_g = gi_tb[..., 2*H:3*H].contiguous()
    gi_o = gi_tb[..., 3*H:4*H].contiguous()
    del gi_tb

    h_out_tb = torch.empty(T, B, H, device=dev, dtype=dt)
    c_out_tb = torch.empty(T, B, H, device=dev, dtype=dt)

    if save_for_backward:
        si_all = torch.empty(T, B, H, device=dev, dtype=dt)
        sf_all = torch.empty(T, B, H, device=dev, dtype=dt)
        sg_all = torch.empty(T, B, H, device=dev, dtype=dt)
        so_all = torch.empty(T, B, H, device=dev, dtype=dt)
        sc_all = torch.empty(T, B, H, device=dev, dtype=dt)
        gh_i_all = torch.empty(T, B, H, device=dev, dtype=dt)
        gh_f_all = torch.empty(T, B, H, device=dev, dtype=dt)
        gh_g_all = torch.empty(T, B, H, device=dev, dtype=dt)
        gh_o_all = torch.empty(T, B, H, device=dev, dtype=dt)

    h, c = h0, c0
    for t in range(T):
        gh = F.linear(h, W_hh, b_hh)                         # [B, 4H]
        ghi, ghf, ghg, gho = gh.split(H, dim=-1)
        ghi = ghi.contiguous(); ghf = ghf.contiguous()
        ghg = ghg.contiguous(); gho = gho.contiguous()

        h, c, si, sf, sg, so, sc = _tgl_lstm_gate_fwd(
            gi_i[t], gi_f[t], gi_g[t], gi_o[t],
            ghi, ghf, ghg, gho, c,
            theta_i, tau_i, theta_f, tau_f, theta_g, tau_g,
            theta_o, tau_o, theta_c, tau_c,
        )
        h_out_tb[t] = h
        c_out_tb[t] = c
        if save_for_backward:
            si_all[t] = si; sf_all[t] = sf; sg_all[t] = sg
            so_all[t] = so; sc_all[t] = sc
            gh_i_all[t] = ghi; gh_f_all[t] = ghf
            gh_g_all[t] = ghg; gh_o_all[t] = gho

    h_out = h_out_tb.transpose(0, 1).contiguous()

    saved = None
    if save_for_backward:
        saved = dict(
            h_out_tb=h_out_tb, c_out_tb=c_out_tb, h0=h0, c0=c0,
            si_all=si_all, sf_all=sf_all, sg_all=sg_all, so_all=so_all, sc_all=sc_all,
            gh_i_all=gh_i_all, gh_f_all=gh_f_all, gh_g_all=gh_g_all, gh_o_all=gh_o_all,
            gi_i=gi_i, gi_f=gi_f, gi_g=gi_g, gi_o=gi_o,
            x_tb=x_tb, W_ih=W_ih, W_hh=W_hh,
            theta_i=theta_i, tau_i=tau_i, theta_f=theta_f, tau_f=tau_f,
            theta_g=theta_g, tau_g=tau_g, theta_o=theta_o, tau_o=tau_o,
            theta_c=theta_c, tau_c=tau_c,
        )
    return h_out, saved


# ── Triton backward step kernel ─────────────────────────────────────────────

@triton.jit
def _tgl_lstm_gate_bwd_kernel(
    dh_ptr, dc_next_ptr,
    si_ptr, sf_ptr, sg_ptr, so_ptr, sc_ptr,
    gi_i_ptr, gi_f_ptr, gi_g_ptr, gi_o_ptr,
    gh_i_ptr, gh_f_ptr, gh_g_ptr, gh_o_ptr,
    c_prev_ptr, c_new_ptr,
    theta_i_ptr, tau_i_ptr, theta_f_ptr, tau_f_ptr,
    theta_g_ptr, tau_g_ptr, theta_o_ptr, tau_o_ptr,
    theta_c_ptr, tau_c_ptr,
    # outputs
    dc_prev_ptr,          # [B, H]
    dgi_ptr,              # [B, 4H]
    dgh_ptr,              # [B, 4H]
    # accumulated per-param [H] (atomic add across B)
    dtheta_i_ptr, dtheta_f_ptr, dtheta_g_ptr, dtheta_o_ptr, dtheta_c_ptr,
    dltau_i_ptr, dltau_f_ptr, dltau_g_ptr, dltau_o_ptr, dltau_c_ptr,
    B, H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    b = tl.program_id(0)
    hb = tl.program_id(1)
    h_off = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = h_off < H
    bh = b * H + h_off
    b4h = b * 4 * H

    dh = tl.load(dh_ptr + bh, mask=mask, other=0.0)
    dc_next = tl.load(dc_next_ptr + bh, mask=mask, other=0.0)

    si = tl.load(si_ptr + bh, mask=mask, other=0.0)
    sf = tl.load(sf_ptr + bh, mask=mask, other=0.0)
    sg = tl.load(sg_ptr + bh, mask=mask, other=0.0)
    so = tl.load(so_ptr + bh, mask=mask, other=0.0)
    sc = tl.load(sc_ptr + bh, mask=mask, other=0.0)
    c_prev = tl.load(c_prev_ptr + bh, mask=mask, other=0.0)
    c_new = tl.load(c_new_ptr + bh, mask=mask, other=0.0)

    ti = tl.load(tau_i_ptr + h_off, mask=mask, other=1.0)
    tf_val = tl.load(tau_f_ptr + h_off, mask=mask, other=1.0)
    tg = tl.load(tau_g_ptr + h_off, mask=mask, other=1.0)
    to = tl.load(tau_o_ptr + h_off, mask=mask, other=1.0)
    tc = tl.load(tau_c_ptr + h_off, mask=mask, other=1.0)
    qi = tl.load(theta_i_ptr + h_off, mask=mask, other=0.0)
    qf = tl.load(theta_f_ptr + h_off, mask=mask, other=0.0)
    qg = tl.load(theta_g_ptr + h_off, mask=mask, other=0.0)
    qo = tl.load(theta_o_ptr + h_off, mask=mask, other=0.0)
    qc = tl.load(theta_c_ptr + h_off, mask=mask, other=0.0)

    gi_i = tl.load(gi_i_ptr + bh, mask=mask, other=0.0)
    gi_f = tl.load(gi_f_ptr + bh, mask=mask, other=0.0)
    gi_g = tl.load(gi_g_ptr + bh, mask=mask, other=0.0)
    gi_o = tl.load(gi_o_ptr + bh, mask=mask, other=0.0)
    gh_i = tl.load(gh_i_ptr + bh, mask=mask, other=0.0)
    gh_f = tl.load(gh_f_ptr + bh, mask=mask, other=0.0)
    gh_g = tl.load(gh_g_ptr + bh, mask=mask, other=0.0)
    gh_o = tl.load(gh_o_ptr + bh, mask=mask, other=0.0)

    tanh_c = 2.0 * sc - 1.0
    g_act = 2.0 * sg - 1.0

    # h = o * tanh_c
    do = dh * tanh_c
    d_tanh_c = dh * so
    # tanh_c = 2*sc - 1 → d(sc) = 2 * d_tanh_c
    dsc = 2.0 * d_tanh_c
    # sc = σ(tc*(c_new - qc))
    dpre_c = dsc * sc * (1.0 - sc)
    dc_from_h = dpre_c * tc

    dc = dc_from_h + dc_next

    # c' = f*c_prev + i*g
    df = dc * c_prev
    di = dc * g_act
    dg = dc * si
    dc_prev = dc * sf

    # o gate: so = σ(to*(pre_o - qo))
    dpre_o = do * so * (1.0 - so)
    log_arg_o = gi_o + gh_o - qo
    dgi_o = dpre_o * to
    dgh_o = dpre_o * to
    dq_o = -dpre_o * to
    dlt_o = dpre_o * log_arg_o * to

    # i gate
    dpre_i = di * si * (1.0 - si)
    log_arg_i = gi_i + gh_i - qi
    dgi_i = dpre_i * ti
    dgh_i = dpre_i * ti
    dq_i = -dpre_i * ti
    dlt_i = dpre_i * log_arg_i * ti

    # f gate
    dpre_f = df * sf * (1.0 - sf)
    log_arg_f = gi_f + gh_f - qf
    dgi_f = dpre_f * tf_val
    dgh_f = dpre_f * tf_val
    dq_f = -dpre_f * tf_val
    dlt_f = dpre_f * log_arg_f * tf_val

    # g gate: sg = σ(tg*(pre_g - qg)), g = 2*sg - 1 → dsg = 2*dg
    dsg = 2.0 * dg
    dpre_g = dsg * sg * (1.0 - sg)
    log_arg_g = gi_g + gh_g - qg
    dgi_g = dpre_g * tg
    dgh_g = dpre_g * tg
    dq_g = -dpre_g * tg
    dlt_g = dpre_g * log_arg_g * tg

    # c tanh params
    log_arg_c = c_new - qc
    dq_c = -dpre_c * tc
    dlt_c = dpre_c * log_arg_c * tc

    # Store dgi, dgh: [B, 4H] layout [i, f, g, o]
    tl.store(dgi_ptr + b4h + 0*H + h_off, dgi_i, mask=mask)
    tl.store(dgi_ptr + b4h + 1*H + h_off, dgi_f, mask=mask)
    tl.store(dgi_ptr + b4h + 2*H + h_off, dgi_g, mask=mask)
    tl.store(dgi_ptr + b4h + 3*H + h_off, dgi_o, mask=mask)
    tl.store(dgh_ptr + b4h + 0*H + h_off, dgh_i, mask=mask)
    tl.store(dgh_ptr + b4h + 1*H + h_off, dgh_f, mask=mask)
    tl.store(dgh_ptr + b4h + 2*H + h_off, dgh_g, mask=mask)
    tl.store(dgh_ptr + b4h + 3*H + h_off, dgh_o, mask=mask)

    tl.store(dc_prev_ptr + bh, dc_prev, mask=mask)

    # Atomic accumulate param grads
    tl.atomic_add(dtheta_i_ptr + h_off, dq_i, mask=mask)
    tl.atomic_add(dtheta_f_ptr + h_off, dq_f, mask=mask)
    tl.atomic_add(dtheta_g_ptr + h_off, dq_g, mask=mask)
    tl.atomic_add(dtheta_o_ptr + h_off, dq_o, mask=mask)
    tl.atomic_add(dtheta_c_ptr + h_off, dq_c, mask=mask)
    tl.atomic_add(dltau_i_ptr + h_off, dlt_i, mask=mask)
    tl.atomic_add(dltau_f_ptr + h_off, dlt_f, mask=mask)
    tl.atomic_add(dltau_g_ptr + h_off, dlt_g, mask=mask)
    tl.atomic_add(dltau_o_ptr + h_off, dlt_o, mask=mask)
    tl.atomic_add(dltau_c_ptr + h_off, dlt_c, mask=mask)


def _tgl_lstm_gate_bwd(dh, dc_next, si, sf, sg, so, sc,
                       gi_i, gi_f, gi_g, gi_o,
                       gh_i, gh_f, gh_g, gh_o,
                       c_prev, c_new,
                       theta_i, tau_i, theta_f, tau_f,
                       theta_g, tau_g, theta_o, tau_o,
                       theta_c, tau_c,
                       dc_prev_buf, dgi_buf, dgh_buf,
                       acc_dtheta_i, acc_dtheta_f, acc_dtheta_g, acc_dtheta_o, acc_dtheta_c,
                       acc_dltau_i, acc_dltau_f, acc_dltau_g, acc_dltau_o, acc_dltau_c):
    B, H = dh.shape
    BLK = 128
    grid = (B, triton.cdiv(H, BLK))
    _tgl_lstm_gate_bwd_kernel[grid](
        dh, dc_next, si, sf, sg, so, sc,
        gi_i, gi_f, gi_g, gi_o,
        gh_i, gh_f, gh_g, gh_o,
        c_prev, c_new,
        theta_i, tau_i, theta_f, tau_f,
        theta_g, tau_g, theta_o, tau_o,
        theta_c, tau_c,
        dc_prev_buf, dgi_buf, dgh_buf,
        acc_dtheta_i, acc_dtheta_f, acc_dtheta_g, acc_dtheta_o, acc_dtheta_c,
        acc_dltau_i, acc_dltau_f, acc_dltau_g, acc_dltau_o, acc_dltau_c,
        B, H, BLOCK_H=BLK,
    )


# ── Backward T-loop ────────────────────────────────────────────────────────

def _backward_fused_loop(
    grad_h_out_tb, h_out_tb, c_out_tb, h0, c0, x_tb, W_ih, W_hh,
    si_all, sf_all, sg_all, so_all, sc_all,
    gh_i_all, gh_f_all, gh_g_all, gh_o_all,
    gi_i, gi_f, gi_g, gi_o,
    theta_i, tau_i, theta_f, tau_f, theta_g, tau_g,
    theta_o, tau_o, theta_c, tau_c,
    B, T, H, Din,
):
    dev, dt = h_out_tb.device, h_out_tb.dtype

    dgi_all = torch.empty(T, B, 4*H, device=dev, dtype=dt)
    dgh_all = torch.empty(T, B, 4*H, device=dev, dtype=dt)
    dh_buf = torch.empty(B, H, device=dev, dtype=dt)
    dc_prev_buf = torch.empty(B, H, device=dev, dtype=dt)

    acc = {}
    for n in 'ifgoc':
        acc[f'dtheta_{n}'] = torch.zeros(H, device=dev, dtype=dt)
        acc[f'dltau_{n}'] = torch.zeros(H, device=dev, dtype=dt)

    dh_next = torch.zeros(B, H, device=dev, dtype=dt)
    dc_next = torch.zeros(B, H, device=dev, dtype=dt)

    for t in range(T-1, -1, -1):
        c_prev = c_out_tb[t-1] if t > 0 else c0
        torch.add(grad_h_out_tb[t], dh_next, out=dh_buf)

        _tgl_lstm_gate_bwd(
            dh_buf, dc_next,
            si_all[t], sf_all[t], sg_all[t], so_all[t], sc_all[t],
            gi_i[t], gi_f[t], gi_g[t], gi_o[t],
            gh_i_all[t], gh_f_all[t], gh_g_all[t], gh_o_all[t],
            c_prev, c_out_tb[t],
            theta_i, tau_i, theta_f, tau_f,
            theta_g, tau_g, theta_o, tau_o,
            theta_c, tau_c,
            dc_prev_buf, dgi_all[t], dgh_all[t],
            acc['dtheta_i'], acc['dtheta_f'], acc['dtheta_g'], acc['dtheta_o'], acc['dtheta_c'],
            acc['dltau_i'], acc['dltau_f'], acc['dltau_g'], acc['dltau_o'], acc['dltau_c'],
        )
        # dh_next = dgh @ W_hh (recurrent gradient on h_prev)
        dh_next = torch.mm(dgh_all[t].reshape(B, 4*H), W_hh)  # [B, 4H] @ [4H, H] → [B, H]
        # Wait — W_hh is [4H, H]. dgh is [B, 4H]. We want dh_prev += dgh @ W_hh^T... no.
        # Actually: gh = h_prev @ W_hh^T + b. So d(h_prev) = dgh @ W_hh (since W_hh is [4H, H],
        # and gh = F.linear(h, W_hh, b) = h @ W_hh^T + b → d(h) = dgh @ W_hh).
        # torch.mm(dgh_all[t].view(B, 4*H), W_hh) → [B, 4H] @ [4H, H] → [B, H] ✓
        dc_next = dc_prev_buf

    # Post-loop big GEMMs
    dgi_flat = dgi_all.reshape(T*B, 4*H)
    x_flat = x_tb.reshape(T*B, Din)
    dW_ih = dgi_flat.T @ x_flat                                # [4H, Din]
    db_ih = dgi_flat.sum(0)                                     # [4H]
    dx_tb = (dgi_flat @ W_ih).reshape(T, B, Din)
    dx = dx_tb.transpose(0, 1).contiguous()

    dgh_flat = dgh_all.reshape(T*B, 4*H)
    h_prev_all = torch.cat([h0.unsqueeze(0), h_out_tb[:-1]], dim=0)
    h_prev_flat = h_prev_all.reshape(T*B, H)
    dW_hh = dgh_flat.T @ h_prev_flat                            # [4H, H]
    db_hh = dgh_flat.sum(0)                                     # [4H]

    dh0 = dh_next
    dc0 = dc_next

    return (dx, dh0, dc0, dW_ih, dW_hh, db_ih, db_hh,
            acc['dtheta_i'], acc['dltau_i'],
            acc['dtheta_f'], acc['dltau_f'],
            acc['dtheta_g'], acc['dltau_g'],
            acc['dtheta_o'], acc['dltau_o'],
            acc['dtheta_c'], acc['dltau_c'])


# ── autograd.Function ───────────────────────────────────────────────────────

class TGLLSTMTrainFn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, h0, c0, W_ih, W_hh, b_ih, b_hh,
                theta_i, log_tau_i, theta_f, log_tau_f,
                theta_g, log_tau_g, theta_o, log_tau_o,
                theta_c, log_tau_c):
        tau_i = log_tau_i.exp(); tau_f = log_tau_f.exp()
        tau_g = log_tau_g.exp(); tau_o = log_tau_o.exp()
        tau_c = log_tau_c.exp()
        h_out, saved = tgl_lstm_forward(
            x, h0, c0, W_ih, W_hh, b_ih, b_hh,
            theta_i, tau_i, theta_f, tau_f, theta_g, tau_g,
            theta_o, tau_o, theta_c, tau_c,
            save_for_backward=True,
        )
        ctx.save_for_backward(
            x, h0, c0, W_ih, W_hh, b_ih, b_hh,
            theta_i, log_tau_i, theta_f, log_tau_f,
            theta_g, log_tau_g, theta_o, log_tau_o,
            theta_c, log_tau_c,
            saved['h_out_tb'], saved['c_out_tb'], saved['x_tb'],
            saved['si_all'], saved['sf_all'], saved['sg_all'],
            saved['so_all'], saved['sc_all'],
            saved['gh_i_all'], saved['gh_f_all'],
            saved['gh_g_all'], saved['gh_o_all'],
            saved['gi_i'], saved['gi_f'], saved['gi_g'], saved['gi_o'],
        )
        return h_out

    @staticmethod
    def backward(ctx, grad_h_out):
        (x, h0, c0, W_ih, W_hh, b_ih, b_hh,
         theta_i, log_tau_i, theta_f, log_tau_f,
         theta_g, log_tau_g, theta_o, log_tau_o,
         theta_c, log_tau_c,
         h_out_tb, c_out_tb, x_tb,
         si_all, sf_all, sg_all, so_all, sc_all,
         gh_i_all, gh_f_all, gh_g_all, gh_o_all,
         gi_i, gi_f, gi_g, gi_o) = ctx.saved_tensors

        B, T, Din = x.shape
        H = h0.shape[1]
        tau_i = log_tau_i.exp(); tau_f = log_tau_f.exp()
        tau_g = log_tau_g.exp(); tau_o = log_tau_o.exp()
        tau_c = log_tau_c.exp()

        grad_h_out_tb = grad_h_out.transpose(0, 1).contiguous()

        (dx, dh0, dc0, dW_ih, dW_hh, db_ih, db_hh,
         dtheta_i, dltau_i, dtheta_f, dltau_f,
         dtheta_g, dltau_g, dtheta_o, dltau_o,
         dtheta_c, dltau_c) = _backward_fused_loop(
            grad_h_out_tb, h_out_tb, c_out_tb, h0, c0, x_tb, W_ih, W_hh,
            si_all, sf_all, sg_all, so_all, sc_all,
            gh_i_all, gh_f_all, gh_g_all, gh_o_all,
            gi_i, gi_f, gi_g, gi_o,
            theta_i, tau_i, theta_f, tau_f, theta_g, tau_g,
            theta_o, tau_o, theta_c, tau_c,
            B, T, H, Din,
        )

        # dlog_tau = dltau (which is d wrt tau) * tau (chain rule for exp)
        # The Triton kernel already outputs dltau * tau internally.
        # Actually let me check: in the bwd kernel, dlt_i = dpre_i * log_arg_i * ti
        # That's d(loss)/d(tau_i) * tau_i — which equals d(loss)/d(log_tau_i). Correct.

        return (dx, dh0, dc0, dW_ih, dW_hh, db_ih, db_hh,
                dtheta_i, dltau_i, dtheta_f, dltau_f,
                dtheta_g, dltau_g, dtheta_o, dltau_o,
                dtheta_c, dltau_c)


def tgl_lstm_train(x, h0, c0, W_ih, W_hh, b_ih, b_hh,
                   theta_i, log_tau_i, theta_f, log_tau_f,
                   theta_g, log_tau_g, theta_o, log_tau_o,
                   theta_c, log_tau_c):
    """Drop-in training function. x: [B, T, Din], h0/c0: [B, H]."""
    return TGLLSTMTrainFn.apply(
        x, h0, c0, W_ih, W_hh, b_ih, b_hh,
        theta_i, log_tau_i, theta_f, log_tau_f,
        theta_g, log_tau_g, theta_o, log_tau_o,
        theta_c, log_tau_c,
    )


# ── Verification ────────────────────────────────────────────────────────────

def verify_gradients(device='cuda', seed=0, T=8, B=4, I=16, H=12):
    """Numerical gradcheck on tgl_lstm_train."""
    torch.manual_seed(seed)
    kw = dict(device=device, dtype=torch.float64, requires_grad=True)

    x = torch.randn(B, T, I, **kw)
    h0 = torch.zeros(B, H, **kw)
    c0 = torch.zeros(B, H, **kw)
    W_ih = torch.randn(4*H, I, **kw) * 0.1
    W_hh = torch.randn(4*H, H, **kw) * 0.1
    b_ih = torch.randn(4*H, **kw) * 0.01
    b_hh = torch.randn(4*H, **kw) * 0.01
    params = {}
    for n in 'ifgo':
        params[f'theta_{n}'] = torch.randn(H, **kw) * 0.1
        params[f'log_tau_{n}'] = torch.randn(H, **kw) * 0.1
    for n in ['c']:
        params[f'theta_{n}'] = torch.randn(H, **kw) * 0.1
        params[f'log_tau_{n}'] = (torch.randn(H, **kw) * 0.1 + math.log(2.0))

    inputs = (x, h0, c0, W_ih, W_hh, b_ih, b_hh,
              params['theta_i'], params['log_tau_i'],
              params['theta_f'], params['log_tau_f'],
              params['theta_g'], params['log_tau_g'],
              params['theta_o'], params['log_tau_o'],
              params['theta_c'], params['log_tau_c'])

    ok = torch.autograd.gradcheck(tgl_lstm_train, inputs, eps=1e-5, atol=1e-3, rtol=1e-3)
    print(f"[tgl_lstm_train] gradcheck {'PASSED' if ok else 'FAILED'}")
    return ok


if __name__ == '__main__':
    verify_gradients()
