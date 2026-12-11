"""TGL-LSTM-L4 training kernel: Triton fwd + custom BPTT bwd with per-gate (s, c).

Extends tgl_lstm_train.py to support TGLLSTMCellL4 — each LSTM gate carries
learnable per-unit (s_g, c_g) on top of (theta_g, log_tau_g):

    i      = c_i + s_i · σ(τ_i·(pre_i - θ_i))
    f      = c_f + s_f · σ(τ_f·(pre_f - θ_f))
    g_act  = c_g + s_g · (2·σ(τ_g·(pre_g - θ_g)) - 1)
    o      = c_o + s_o · σ(τ_o·(pre_o - θ_o))
    c_new  = f · c_prev + i · g_act
    tanh_c = c_c + s_c · (2·σ(τ_c·(c_new - θ_c)) - 1)
    h_new  = o · tanh_c

Identity init (s=1, c=0 for sigmoid gates; s=1, c=0 with the 2σ-1 already in
g_act / tanh_c) reproduces the K=1 TGLLSTMCell behavior bit-exactly modulo
the extra fma ops.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ── Triton forward step kernel ──────────────────────────────────────────────

@triton.jit
def _tgl_lstm_l4_gate_fwd_kernel(
    gi_i_ptr, gi_f_ptr, gi_g_ptr, gi_o_ptr,
    gh_i_ptr, gh_f_ptr, gh_g_ptr, gh_o_ptr,
    c_prev_ptr,
    theta_i_ptr, tau_i_ptr, theta_f_ptr, tau_f_ptr,
    theta_g_ptr, tau_g_ptr, theta_o_ptr, tau_o_ptr,
    theta_c_ptr, tau_c_ptr,
    s_i_ptr, c_i_ptr, s_f_ptr, c_f_ptr,
    s_g_ptr, c_g_ptr, s_o_ptr, c_o_ptr,
    s_c_ptr, c_c_ptr,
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
    s_i = tl.load(s_i_ptr + h_off, mask=mask, other=1.0)
    c_i = tl.load(c_i_ptr + h_off, mask=mask, other=0.0)
    s_f = tl.load(s_f_ptr + h_off, mask=mask, other=1.0)
    c_f = tl.load(c_f_ptr + h_off, mask=mask, other=0.0)
    s_g = tl.load(s_g_ptr + h_off, mask=mask, other=1.0)
    c_g = tl.load(c_g_ptr + h_off, mask=mask, other=0.0)
    s_o = tl.load(s_o_ptr + h_off, mask=mask, other=1.0)
    c_o = tl.load(c_o_ptr + h_off, mask=mask, other=0.0)
    s_c = tl.load(s_c_ptr + h_off, mask=mask, other=1.0)
    c_c = tl.load(c_c_ptr + h_off, mask=mask, other=0.0)

    si = tl.sigmoid(ti * (gi_i + gh_i - qi))
    sf = tl.sigmoid(tf * (gi_f + gh_f - qf))
    sg = tl.sigmoid(tg * (gi_g + gh_g - qg))
    so = tl.sigmoid(to * (gi_o + gh_o - qo))

    i_v = c_i + s_i * si
    f_v = c_f + s_f * sf
    g_v = c_g + s_g * (2.0 * sg - 1.0)
    o_v = c_o + s_o * so

    c_new = f_v * c_prev + i_v * g_v
    sc = tl.sigmoid(tc * (c_new - qc))
    tanh_c = c_c + s_c * (2.0 * sc - 1.0)
    h_new = o_v * tanh_c

    tl.store(h_out_ptr + bh, h_new, mask=mask)
    tl.store(c_out_ptr + bh, c_new, mask=mask)
    tl.store(sig_i_ptr + bh, si, mask=mask)
    tl.store(sig_f_ptr + bh, sf, mask=mask)
    tl.store(sig_g_ptr + bh, sg, mask=mask)
    tl.store(sig_o_ptr + bh, so, mask=mask)
    tl.store(sig_c_ptr + bh, sc, mask=mask)


def _tgl_lstm_l4_gate_fwd(gi_i, gi_f, gi_g, gi_o, gh_i, gh_f, gh_g, gh_o, c_prev,
                          theta_i, tau_i, theta_f, tau_f, theta_g, tau_g,
                          theta_o, tau_o, theta_c, tau_c,
                          s_i, c_i, s_f, c_f, s_g, c_g, s_o, c_o, s_c, c_c):
    B, H = c_prev.shape
    h_new = torch.empty(B, H, device=c_prev.device, dtype=c_prev.dtype)
    c_new = torch.empty_like(h_new)
    si = torch.empty_like(h_new); sf = torch.empty_like(h_new)
    sg = torch.empty_like(h_new); so = torch.empty_like(h_new)
    sc = torch.empty_like(h_new)
    BLK = 128
    grid = (B, triton.cdiv(H, BLK))
    _tgl_lstm_l4_gate_fwd_kernel[grid](
        gi_i, gi_f, gi_g, gi_o, gh_i, gh_f, gh_g, gh_o, c_prev,
        theta_i, tau_i, theta_f, tau_f, theta_g, tau_g,
        theta_o, tau_o, theta_c, tau_c,
        s_i, c_i, s_f, c_f, s_g, c_g, s_o, c_o, s_c, c_c,
        h_new, c_new, si, sf, sg, so, sc,
        B, H, BLOCK_H=BLK,
    )
    return h_new, c_new, si, sf, sg, so, sc


# ── Full-sequence forward ───────────────────────────────────────────────────

def tgl_lstm_l4_forward(x, h0, c0, W_ih, W_hh, b_ih, b_hh,
                        theta_i, tau_i, theta_f, tau_f, theta_g, tau_g,
                        theta_o, tau_o, theta_c, tau_c,
                        s_i, c_i, s_f, c_f, s_g, c_g, s_o, c_o, s_c, c_c,
                        save_for_backward=True):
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

        h, c, si, sf, sg, so, sc = _tgl_lstm_l4_gate_fwd(
            gi_i[t], gi_f[t], gi_g[t], gi_o[t],
            ghi, ghf, ghg, gho, c,
            theta_i, tau_i, theta_f, tau_f, theta_g, tau_g,
            theta_o, tau_o, theta_c, tau_c,
            s_i, c_i, s_f, c_f, s_g, c_g, s_o, c_o, s_c, c_c,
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
            s_i=s_i, c_i=c_i, s_f=s_f, c_f=c_f,
            s_g=s_g, c_g=c_g, s_o=s_o, c_o=c_o,
            s_c=s_c, c_c=c_c,
        )
    return h_out, saved


# ── Triton backward step kernel ─────────────────────────────────────────────

@triton.jit
def _tgl_lstm_l4_gate_bwd_kernel(
    dh_ptr, dc_next_ptr,
    si_ptr, sf_ptr, sg_ptr, so_ptr, sc_ptr,
    gi_i_ptr, gi_f_ptr, gi_g_ptr, gi_o_ptr,
    gh_i_ptr, gh_f_ptr, gh_g_ptr, gh_o_ptr,
    c_prev_ptr, c_new_ptr,
    theta_i_ptr, tau_i_ptr, theta_f_ptr, tau_f_ptr,
    theta_g_ptr, tau_g_ptr, theta_o_ptr, tau_o_ptr,
    theta_c_ptr, tau_c_ptr,
    s_i_ptr, c_i_ptr, s_f_ptr, c_f_ptr,
    s_g_ptr, c_g_ptr, s_o_ptr, c_o_ptr,
    s_c_ptr, c_c_ptr,
    # outputs
    dc_prev_ptr,          # [B, H]
    dgi_ptr,              # [B, 4H]
    dgh_ptr,              # [B, 4H]
    # accumulated per-param [H] (atomic add across B)
    dtheta_i_ptr, dtheta_f_ptr, dtheta_g_ptr, dtheta_o_ptr, dtheta_c_ptr,
    dltau_i_ptr, dltau_f_ptr, dltau_g_ptr, dltau_o_ptr, dltau_c_ptr,
    ds_i_ptr, dc_i_ptr, ds_f_ptr, dc_f_ptr,
    ds_g_ptr, dc_g_ptr, ds_o_ptr, dc_o_ptr,
    ds_c_ptr, dc_c_ptr,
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

    s_i = tl.load(s_i_ptr + h_off, mask=mask, other=1.0)
    s_f = tl.load(s_f_ptr + h_off, mask=mask, other=1.0)
    s_g = tl.load(s_g_ptr + h_off, mask=mask, other=1.0)
    s_o = tl.load(s_o_ptr + h_off, mask=mask, other=1.0)
    s_c = tl.load(s_c_ptr + h_off, mask=mask, other=1.0)
    c_i_v = tl.load(c_i_ptr + h_off, mask=mask, other=0.0)
    c_f_v = tl.load(c_f_ptr + h_off, mask=mask, other=0.0)
    c_g_v = tl.load(c_g_ptr + h_off, mask=mask, other=0.0)
    c_o_v = tl.load(c_o_ptr + h_off, mask=mask, other=0.0)
    c_c_v = tl.load(c_c_ptr + h_off, mask=mask, other=0.0)

    gi_i = tl.load(gi_i_ptr + bh, mask=mask, other=0.0)
    gi_f = tl.load(gi_f_ptr + bh, mask=mask, other=0.0)
    gi_g = tl.load(gi_g_ptr + bh, mask=mask, other=0.0)
    gi_o = tl.load(gi_o_ptr + bh, mask=mask, other=0.0)
    gh_i = tl.load(gh_i_ptr + bh, mask=mask, other=0.0)
    gh_f = tl.load(gh_f_ptr + bh, mask=mask, other=0.0)
    gh_g = tl.load(gh_g_ptr + bh, mask=mask, other=0.0)
    gh_o = tl.load(gh_o_ptr + bh, mask=mask, other=0.0)

    # Recompute gate values
    i_val = c_i_v + s_i * si
    f_val = c_f_v + s_f * sf
    g_act = c_g_v + s_g * (2.0 * sg - 1.0)
    o_val = c_o_v + s_o * so
    tanh_c = c_c_v + s_c * (2.0 * sc - 1.0)

    # h_new = o_val * tanh_c
    do = dh * tanh_c                    # ∂L/∂o_val
    d_tanh_c = dh * o_val               # ∂L/∂tanh_c
    # tanh_c = c_c + s_c * (2*sc - 1)
    ds_c_local = d_tanh_c * (2.0 * sc - 1.0)
    dc_c_local = d_tanh_c
    dsc = d_tanh_c * s_c * 2.0
    # sc = σ(tc*(c_new - qc))
    dpre_c = dsc * sc * (1.0 - sc)
    dc_from_h = dpre_c * tc

    dc = dc_from_h + dc_next

    # c_new = f_val * c_prev + i_val * g_act
    df_val = dc * c_prev               # ∂L/∂f_val
    di_val = dc * g_act                # ∂L/∂i_val
    dg_act = dc * i_val                # ∂L/∂g_act
    dc_prev = dc * f_val

    # Affine pass-through for each gate
    ds_i_local = di_val * si
    dc_i_local = di_val
    dsi_inner = di_val * s_i

    ds_f_local = df_val * sf
    dc_f_local = df_val
    dsf_inner = df_val * s_f

    ds_g_local = dg_act * (2.0 * sg - 1.0)
    dc_g_local = dg_act
    dsg_inner = dg_act * s_g * 2.0

    ds_o_local = do * so
    dc_o_local = do
    dso_inner = do * s_o

    # Through sigmoids back to pre-activations
    dpre_o = dso_inner * so * (1.0 - so)
    log_arg_o = gi_o + gh_o - qo
    dgi_o = dpre_o * to
    dgh_o = dpre_o * to
    dq_o = -dpre_o * to
    dlt_o = dpre_o * log_arg_o * to

    dpre_i = dsi_inner * si * (1.0 - si)
    log_arg_i = gi_i + gh_i - qi
    dgi_i = dpre_i * ti
    dgh_i = dpre_i * ti
    dq_i = -dpre_i * ti
    dlt_i = dpre_i * log_arg_i * ti

    dpre_f = dsf_inner * sf * (1.0 - sf)
    log_arg_f = gi_f + gh_f - qf
    dgi_f = dpre_f * tf_val
    dgh_f = dpre_f * tf_val
    dq_f = -dpre_f * tf_val
    dlt_f = dpre_f * log_arg_f * tf_val

    dpre_g = dsg_inner * sg * (1.0 - sg)
    log_arg_g = gi_g + gh_g - qg
    dgi_g = dpre_g * tg
    dgh_g = dpre_g * tg
    dq_g = -dpre_g * tg
    dlt_g = dpre_g * log_arg_g * tg

    log_arg_c = c_new - qc
    dq_c = -dpre_c * tc
    dlt_c = dpre_c * log_arg_c * tc

    # Store dgi, dgh
    tl.store(dgi_ptr + b4h + 0*H + h_off, dgi_i, mask=mask)
    tl.store(dgi_ptr + b4h + 1*H + h_off, dgi_f, mask=mask)
    tl.store(dgi_ptr + b4h + 2*H + h_off, dgi_g, mask=mask)
    tl.store(dgi_ptr + b4h + 3*H + h_off, dgi_o, mask=mask)
    tl.store(dgh_ptr + b4h + 0*H + h_off, dgh_i, mask=mask)
    tl.store(dgh_ptr + b4h + 1*H + h_off, dgh_f, mask=mask)
    tl.store(dgh_ptr + b4h + 2*H + h_off, dgh_g, mask=mask)
    tl.store(dgh_ptr + b4h + 3*H + h_off, dgh_o, mask=mask)
    tl.store(dc_prev_ptr + bh, dc_prev, mask=mask)

    # Atomic accumulate per-unit param grads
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
    tl.atomic_add(ds_i_ptr + h_off, ds_i_local, mask=mask)
    tl.atomic_add(dc_i_ptr + h_off, dc_i_local, mask=mask)
    tl.atomic_add(ds_f_ptr + h_off, ds_f_local, mask=mask)
    tl.atomic_add(dc_f_ptr + h_off, dc_f_local, mask=mask)
    tl.atomic_add(ds_g_ptr + h_off, ds_g_local, mask=mask)
    tl.atomic_add(dc_g_ptr + h_off, dc_g_local, mask=mask)
    tl.atomic_add(ds_o_ptr + h_off, ds_o_local, mask=mask)
    tl.atomic_add(dc_o_ptr + h_off, dc_o_local, mask=mask)
    tl.atomic_add(ds_c_ptr + h_off, ds_c_local, mask=mask)
    tl.atomic_add(dc_c_ptr + h_off, dc_c_local, mask=mask)


def _tgl_lstm_l4_gate_bwd(dh, dc_next, si, sf, sg, so, sc,
                          gi_i, gi_f, gi_g, gi_o,
                          gh_i, gh_f, gh_g, gh_o,
                          c_prev, c_new,
                          theta_i, tau_i, theta_f, tau_f,
                          theta_g, tau_g, theta_o, tau_o,
                          theta_c, tau_c,
                          s_i, c_i, s_f, c_f, s_g, c_g, s_o, c_o, s_c, c_c,
                          dc_prev_buf, dgi_buf, dgh_buf,
                          acc_dtheta_i, acc_dtheta_f, acc_dtheta_g, acc_dtheta_o, acc_dtheta_c,
                          acc_dltau_i, acc_dltau_f, acc_dltau_g, acc_dltau_o, acc_dltau_c,
                          acc_ds_i, acc_dc_i, acc_ds_f, acc_dc_f,
                          acc_ds_g, acc_dc_g, acc_ds_o, acc_dc_o,
                          acc_ds_c, acc_dc_c):
    B, H = dh.shape
    BLK = 128
    grid = (B, triton.cdiv(H, BLK))
    _tgl_lstm_l4_gate_bwd_kernel[grid](
        dh, dc_next, si, sf, sg, so, sc,
        gi_i, gi_f, gi_g, gi_o,
        gh_i, gh_f, gh_g, gh_o,
        c_prev, c_new,
        theta_i, tau_i, theta_f, tau_f,
        theta_g, tau_g, theta_o, tau_o,
        theta_c, tau_c,
        s_i, c_i, s_f, c_f, s_g, c_g, s_o, c_o, s_c, c_c,
        dc_prev_buf, dgi_buf, dgh_buf,
        acc_dtheta_i, acc_dtheta_f, acc_dtheta_g, acc_dtheta_o, acc_dtheta_c,
        acc_dltau_i, acc_dltau_f, acc_dltau_g, acc_dltau_o, acc_dltau_c,
        acc_ds_i, acc_dc_i, acc_ds_f, acc_dc_f,
        acc_ds_g, acc_dc_g, acc_ds_o, acc_dc_o,
        acc_ds_c, acc_dc_c,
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
    s_i, c_i, s_f, c_f, s_g, c_g, s_o, c_o, s_c, c_c,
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
        acc[f'ds_{n}'] = torch.zeros(H, device=dev, dtype=dt)
        acc[f'dc_{n}'] = torch.zeros(H, device=dev, dtype=dt)

    dh_next = torch.zeros(B, H, device=dev, dtype=dt)
    dc_next = torch.zeros(B, H, device=dev, dtype=dt)

    for t in range(T-1, -1, -1):
        c_prev = c_out_tb[t-1] if t > 0 else c0
        torch.add(grad_h_out_tb[t], dh_next, out=dh_buf)

        _tgl_lstm_l4_gate_bwd(
            dh_buf, dc_next,
            si_all[t], sf_all[t], sg_all[t], so_all[t], sc_all[t],
            gi_i[t], gi_f[t], gi_g[t], gi_o[t],
            gh_i_all[t], gh_f_all[t], gh_g_all[t], gh_o_all[t],
            c_prev, c_out_tb[t],
            theta_i, tau_i, theta_f, tau_f,
            theta_g, tau_g, theta_o, tau_o,
            theta_c, tau_c,
            s_i, c_i, s_f, c_f, s_g, c_g, s_o, c_o, s_c, c_c,
            dc_prev_buf, dgi_all[t], dgh_all[t],
            acc['dtheta_i'], acc['dtheta_f'], acc['dtheta_g'], acc['dtheta_o'], acc['dtheta_c'],
            acc['dltau_i'], acc['dltau_f'], acc['dltau_g'], acc['dltau_o'], acc['dltau_c'],
            acc['ds_i'], acc['dc_i'], acc['ds_f'], acc['dc_f'],
            acc['ds_g'], acc['dc_g'], acc['ds_o'], acc['dc_o'],
            acc['ds_c'], acc['dc_c'],
        )
        dh_next = torch.mm(dgh_all[t].reshape(B, 4*H), W_hh)
        dc_next = dc_prev_buf

    dgi_flat = dgi_all.reshape(T*B, 4*H)
    x_flat = x_tb.reshape(T*B, Din)
    dW_ih = dgi_flat.T @ x_flat
    db_ih = dgi_flat.sum(0)
    dx_tb = (dgi_flat @ W_ih).reshape(T, B, Din)
    dx = dx_tb.transpose(0, 1).contiguous()

    dgh_flat = dgh_all.reshape(T*B, 4*H)
    h_prev_all = torch.cat([h0.unsqueeze(0), h_out_tb[:-1]], dim=0)
    h_prev_flat = h_prev_all.reshape(T*B, H)
    dW_hh = dgh_flat.T @ h_prev_flat
    db_hh = dgh_flat.sum(0)

    dh0 = dh_next
    dc0 = dc_next

    return (dx, dh0, dc0, dW_ih, dW_hh, db_ih, db_hh,
            acc['dtheta_i'], acc['dltau_i'],
            acc['dtheta_f'], acc['dltau_f'],
            acc['dtheta_g'], acc['dltau_g'],
            acc['dtheta_o'], acc['dltau_o'],
            acc['dtheta_c'], acc['dltau_c'],
            acc['ds_i'], acc['dc_i'],
            acc['ds_f'], acc['dc_f'],
            acc['ds_g'], acc['dc_g'],
            acc['ds_o'], acc['dc_o'],
            acc['ds_c'], acc['dc_c'])


# ── autograd.Function ───────────────────────────────────────────────────────

class TGLLSTML4TrainFn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, h0, c0, W_ih, W_hh, b_ih, b_hh,
                theta_i, log_tau_i, theta_f, log_tau_f,
                theta_g, log_tau_g, theta_o, log_tau_o,
                theta_c, log_tau_c,
                s_i, c_i, s_f, c_f, s_g, c_g, s_o, c_o, s_c, c_c):
        tau_i = log_tau_i.exp(); tau_f = log_tau_f.exp()
        tau_g = log_tau_g.exp(); tau_o = log_tau_o.exp()
        tau_c = log_tau_c.exp()
        h_out, saved = tgl_lstm_l4_forward(
            x, h0, c0, W_ih, W_hh, b_ih, b_hh,
            theta_i, tau_i, theta_f, tau_f, theta_g, tau_g,
            theta_o, tau_o, theta_c, tau_c,
            s_i, c_i, s_f, c_f, s_g, c_g, s_o, c_o, s_c, c_c,
            save_for_backward=True,
        )
        ctx.save_for_backward(
            x, h0, c0, W_ih, W_hh, b_ih, b_hh,
            theta_i, log_tau_i, theta_f, log_tau_f,
            theta_g, log_tau_g, theta_o, log_tau_o,
            theta_c, log_tau_c,
            s_i, c_i, s_f, c_f, s_g, c_g, s_o, c_o, s_c, c_c,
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
         s_i, c_i, s_f, c_f, s_g, c_g, s_o, c_o, s_c, c_c,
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
         dtheta_c, dltau_c,
         ds_i, dc_i, ds_f, dc_f, ds_g, dc_g, ds_o, dc_o, ds_c, dc_c) = _backward_fused_loop(
            grad_h_out_tb, h_out_tb, c_out_tb, h0, c0, x_tb, W_ih, W_hh,
            si_all, sf_all, sg_all, so_all, sc_all,
            gh_i_all, gh_f_all, gh_g_all, gh_o_all,
            gi_i, gi_f, gi_g, gi_o,
            theta_i, tau_i, theta_f, tau_f, theta_g, tau_g,
            theta_o, tau_o, theta_c, tau_c,
            s_i, c_i, s_f, c_f, s_g, c_g, s_o, c_o, s_c, c_c,
            B, T, H, Din,
        )

        return (dx, dh0, dc0, dW_ih, dW_hh, db_ih, db_hh,
                dtheta_i, dltau_i, dtheta_f, dltau_f,
                dtheta_g, dltau_g, dtheta_o, dltau_o,
                dtheta_c, dltau_c,
                ds_i, dc_i, ds_f, dc_f, ds_g, dc_g, ds_o, dc_o, ds_c, dc_c)


def tgl_lstm_l4_train(x, h0, c0, W_ih, W_hh, b_ih, b_hh,
                      theta_i, log_tau_i, theta_f, log_tau_f,
                      theta_g, log_tau_g, theta_o, log_tau_o,
                      theta_c, log_tau_c,
                      s_i, c_i, s_f, c_f, s_g, c_g, s_o, c_o, s_c, c_c):
    return TGLLSTML4TrainFn.apply(
        x, h0, c0, W_ih, W_hh, b_ih, b_hh,
        theta_i, log_tau_i, theta_f, log_tau_f,
        theta_g, log_tau_g, theta_o, log_tau_o,
        theta_c, log_tau_c,
        s_i, c_i, s_f, c_f, s_g, c_g, s_o, c_o, s_c, c_c,
    )


# ── Verification ────────────────────────────────────────────────────────────

def verify_forward_match_l4_python(device='cuda', seed=0, T=8, B=4, I=16, H=12):
    """Forward parity vs the python TGLLSTMCellL4."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'experiments' / 'fig3c_ds2_an4'))
    from tgl_lstm import TGLLSTMCellL4

    torch.manual_seed(seed)
    cell = TGLLSTMCellL4(I, H).to(device)
    with torch.no_grad():
        for n in 'ifgo':
            getattr(cell, f'theta_{n}').uniform_(-0.1, 0.1)
            getattr(cell, f'log_tau_{n}').uniform_(-0.1, 0.1)
            getattr(cell, f's_{n}').uniform_(0.9, 1.1)
            getattr(cell, f'c_{n}').uniform_(-0.05, 0.05)
        cell.theta_g.uniform_(-0.1, 0.1)
        cell.log_tau_g.uniform_(math.log(1.5), math.log(2.5))
        cell.theta_c.uniform_(-0.1, 0.1)
        cell.log_tau_c.uniform_(math.log(1.5), math.log(2.5))
        cell.s_c.uniform_(0.9, 1.1)
        cell.c_c.uniform_(-0.05, 0.05)

    x = torch.randn(B, T, I, device=device)

    h_py = torch.zeros(B, H, device=device); c_py = torch.zeros(B, H, device=device)
    outs = []
    for t in range(T):
        h_py, c_py = cell(x[:, t], (h_py, c_py))
        outs.append(h_py)
    h_py_seq = torch.stack(outs, dim=1)

    h0 = torch.zeros(B, H, device=device); c0 = torch.zeros(B, H, device=device)
    h_tr = tgl_lstm_l4_train(
        x, h0, c0, cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh,
        cell.theta_i, cell.log_tau_i, cell.theta_f, cell.log_tau_f,
        cell.theta_g, cell.log_tau_g, cell.theta_o, cell.log_tau_o,
        cell.theta_c, cell.log_tau_c,
        cell.s_i, cell.c_i, cell.s_f, cell.c_f, cell.s_g, cell.c_g,
        cell.s_o, cell.c_o, cell.s_c, cell.c_c,
    )
    diff = (h_py_seq - h_tr).abs().max().item()
    print(f"[tgl_lstm_l4 fwd parity] max |Δ| = {diff:.2e}")
    assert diff < 1e-4, f"Forward mismatch! {diff}"
    return diff


def verify_gradients(device='cuda', seed=0, T=8, B=4, I=16, H=12):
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
    for n in 'ifgoc':
        params[f's_{n}'] = (torch.ones(H, **kw) + torch.randn(H, **kw) * 0.05)
        params[f'c_{n}'] = (torch.randn(H, **kw) * 0.05)

    inputs = (x, h0, c0, W_ih, W_hh, b_ih, b_hh,
              params['theta_i'], params['log_tau_i'],
              params['theta_f'], params['log_tau_f'],
              params['theta_g'], params['log_tau_g'],
              params['theta_o'], params['log_tau_o'],
              params['theta_c'], params['log_tau_c'],
              params['s_i'], params['c_i'],
              params['s_f'], params['c_f'],
              params['s_g'], params['c_g'],
              params['s_o'], params['c_o'],
              params['s_c'], params['c_c'])

    ok = torch.autograd.gradcheck(tgl_lstm_l4_train, inputs, eps=1e-5, atol=1e-3, rtol=1e-3)
    print(f"[tgl_lstm_l4_train] gradcheck {'PASSED' if ok else 'FAILED'}")
    return ok


if __name__ == '__main__':
    verify_forward_match_l4_python()
    verify_gradients()
