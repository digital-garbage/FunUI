"""Triton kernels for the last stage of the LTX 2.5 video decoder: the window attention worked in small cubes of
neighbouring points, which share most of what they look at, and the norms, rotation and gate around it fused.

Taken from ComfyUI-LTX-Fast-DiffVAE by WhatDreamsCost (GPL-3.0, Copyright 2026 WhatDreamsCost), whose fusing follows
Lightricks/LTX-2 pull request 350 by premantchaudhari (Apache-2.0). The kernels are unchanged; how they are called is
fast_stage.py. The window's edges are NATTEN's: always the full window, moved inward at the border.
"""

import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634
_INIT_M = tl.constexpr(-1.0e10)
_MASK_S = tl.constexpr(-1.0e20)


@triton.jit
def _cube_na3d_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    # Input tensor dimensions (T, H, W of Q/K/V)
    T,
    H,
    W,
    # Core query W slice [q_w_start, q_w_end) -> output has width W_out = q_w_end - q_w_start
    q_w_start,
    W_out,
    num_heads,
    # Strides for Q, K/V (K and V share strides for contiguous/matched buffers)
    qs_b,
    qs_t,
    qs_h,
    qs_w,
    qs_n,
    kvs_b,
    kvs_t,
    kvs_h,
    kvs_w,
    kvs_n,
    # Output strides
    os_b,
    os_t,
    os_h,
    os_w,
    os_n,
    # Pre-multiplied attention scale * log2(e)
    sm_scale_log2,
    # Grid counts
    n_h_blks,
    n_w_blks,
    # Compile-time constants
    KT: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    QT: tl.constexpr,
    QH: tl.constexpr,
    QW: tl.constexpr,
    KH_STEP: tl.constexpr,
    KW_STEP: tl.constexpr,
    HD: tl.constexpr,
):
    # 3D launch grid:
    #   axis 0: w_blk + h_blk * n_w_blks  (spatial locality in L2 cache)
    #   axis 1: t_blk
    #   axis 2: b * num_heads + nh
    pid_hw = tl.program_id(0)
    t_blk = tl.program_id(1)
    pid_bn = tl.program_id(2)

    w_blk = pid_hw % n_w_blks
    h_blk = pid_hw // n_w_blks

    b = pid_bn // num_heads
    nh = pid_bn % num_heads

    # int64 base pointers prevent overflow on 720p/1080p volumes while keeping
    # intra-frame (H, W, D) offsets in fast 32-bit registers.
    b64 = b.to(tl.int64)
    nh64 = nh.to(tl.int64)
    q_base = q_ptr + b64 * qs_b + nh64 * qs_n
    k_base = k_ptr + b64 * kvs_b + nh64 * kvs_n
    v_base = v_ptr + b64 * kvs_b + nh64 * kvs_n
    o_base = out_ptr + b64 * os_b + nh64 * os_n

    # 3D query coordinates inside this (QT, QH, QW) cube
    BLOCK_M: tl.constexpr = QT * QH * QW
    m_idx = tl.arange(0, BLOCK_M)
    qm_w = m_idx % QW
    qm_th = m_idx // QW
    qm_h = qm_th % QH
    qm_t = qm_th // QH

    t0 = t_blk * QT
    h0 = h_blk * QH
    wo0 = w_blk * QW

    tq = t0 + qm_t
    hq = h0 + qm_h
    wo = wo0 + qm_w
    wq = q_w_start + wo

    q_valid = (tq < T) & (hq < H) & (wo < W_out)
    tq_safe = tl.minimum(tq, T - 1)
    hq_safe = tl.minimum(hq, H - 1)
    wq_safe = tl.minimum(wq, W - 1)

    d_off = tl.arange(0, HD)

    # Load Q tile [BLOCK_M, HD]
    q_offs = (
        tq_safe.to(tl.int64)[:, None] * qs_t
        + (hq_safe[:, None] * qs_h + wq_safe[:, None] * qs_w + d_off[None, :]).to(tl.int64)
    )
    q_blk = tl.load(q_base + q_offs, mask=q_valid[:, None], other=0.0)

    # Per-query NATTEN windows (exact inward clamping at boundaries)
    HALF_T: tl.constexpr = KT // 2
    HALF_H: tl.constexpr = KH // 2
    HALF_W: tl.constexpr = KW // 2

    t_lo_q = tl.minimum(tl.maximum(tq_safe - HALF_T, 0), T - KT)
    t_hi_q = t_lo_q + KT
    h_lo_q = tl.minimum(tl.maximum(hq_safe - HALF_H, 0), H - KH)
    h_hi_q = h_lo_q + KH
    w_lo_q = tl.minimum(tl.maximum(wq_safe - HALF_W, 0), W - KW)
    w_hi_q = w_lo_q + KW

    # Cube-wide union bounding box of keys: [kt_lo, kt_hi) x [kh_lo, kh_hi) x [kw_lo, kw_hi)
    t_last = tl.minimum(t0 + QT - 1, T - 1)
    h_last = tl.minimum(h0 + QH - 1, H - 1)
    w_first = q_w_start + wo0
    w_last = tl.minimum(q_w_start + wo0 + QW - 1, q_w_start + W_out - 1)

    kt_lo = tl.minimum(tl.maximum(t0 - HALF_T, 0), T - KT)
    kt_hi = tl.minimum(tl.maximum(t_last - HALF_T, 0), T - KT) + KT

    kh_lo = tl.minimum(tl.maximum(h0 - HALF_H, 0), H - KH)
    kh_hi = tl.minimum(tl.maximum(h_last - HALF_H, 0), H - KH) + KH

    kw_lo = tl.minimum(tl.maximum(w_first - HALF_W, 0), W - KW)
    kw_hi = tl.minimum(tl.maximum(w_last - HALF_W, 0), W - KW) + KW

    # Loop-invariant W offsets and visibility mask for BLOCK_N = KH_STEP * KW_STEP.
    # KW_STEP is power-of-2 >= QW + KW - 1 -> zero runtime integer div/mod.
    BLOCK_N: tl.constexpr = KH_STEP * KW_STEP
    n_idx = tl.arange(0, BLOCK_N)
    nh_off = n_idx // KW_STEP
    nw_off = n_idx % KW_STEP

    kw = kw_lo + nw_off
    kw_in = kw < kw_hi
    kw_safe = tl.minimum(kw, W - 1)

    # Note: w_hi_q <= kw_hi for all queries in the cube, so (kw < w_hi_q) implies kw_in.
    mask_w = (kw[None, :] >= w_lo_q[:, None]) & (kw[None, :] < w_hi_q[:, None])
    # Shared int32 intra-frame W+D offsets for both K and V
    kw_wd_offs = kw_safe[:, None] * kvs_w + d_off[None, :]

    # Online softmax accumulators in FP32.
    # Initializing m_i = -1e10 and setting masked logits to -1e20 ensures:
    #   - On all-masked rows: m_new == m_i -> alpha = exp2(0) = 1, and exp2(-1e20 - m_new) = 0.0
    #   - On first valid tile: alpha = exp2(-1e10 - m_new) = 0.0, masked exp2 = 0.0
    # Eliminating a second mask pass on p and cutting register pressure across the inner loop.
    m_i = tl.full((BLOCK_M,), _INIT_M, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HD), dtype=tl.float32)

    for tk in range(kt_lo, kt_hi):
        mask_t = (tk >= t_lo_q) & (tk < t_hi_q)
        mask_tw = mask_t[:, None] & mask_w

        t_off = tk.to(tl.int64) * kvs_t
        k_t_ptr = k_base + t_off
        v_t_ptr = v_base + t_off

        for hk0 in range(kh_lo, kh_hi, KH_STEP):
            hk = hk0 + nh_off
            hk_in = hk < kh_hi
            hk_safe = tl.minimum(hk, H - 1)
            kv_valid = hk_in & kw_in

            kv_offs = hk_safe[:, None] * kvs_h + kw_wd_offs
            k_blk = tl.load(k_t_ptr + kv_offs, mask=kv_valid[:, None], other=0.0)

            s = tl.dot(q_blk, tl.trans(k_blk)) * sm_scale_log2

            # Note: h_hi_q <= kh_hi for all queries in the cube, so (hk < h_hi_q) implies hk_in.
            vis = mask_tw & (hk[None, :] >= h_lo_q[:, None]) & (hk[None, :] < h_hi_q[:, None])
            s = tl.where(vis, s, _MASK_S)

            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new[:, None])

            l_i = l_i * alpha + tl.sum(p, axis=1)

            v_blk = tl.load(v_t_ptr + kv_offs, mask=kv_valid[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(v_blk.dtype), v_blk)
            m_i = m_new

    out = acc / tl.maximum(l_i, 1.0e-30)[:, None]
    o_offs = (
        tq_safe.to(tl.int64)[:, None] * os_t
        + (hq_safe[:, None] * os_h + tl.minimum(wo, W_out - 1)[:, None] * os_w + d_off[None, :]).to(tl.int64)
    )
    tl.store(o_base + o_offs, out.to(out_ptr.dtype.element_ty), mask=q_valid[:, None])


def _choose_tile_config(kt: int, kh: int, kw: int, t: int, h: int, w_out: int):
    """Select 3D query cube shape and inner K/V tile sizes."""
    qt = 4 if t >= 4 else (2 if t >= 2 else 1)
    qh = 4
    qw = 4
    if qt == 2:
        qh, qw = 4, 8
    elif qt == 1:
        qh, qw = 8, 8

    kw_union = qw + kw - 1
    kw_step = triton.next_power_of_2(max(8, kw_union))
    if kw_step <= 8:
        kh_step = 4
    elif kw_step <= 16:
        kh_step = 2
    else:
        kh_step = 1
    return qt, qh, qw, kh_step, kw_step


def cube_na3d(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kernel_size: tuple[int, int, int] | list[int],
    scale: float | None = None,
    *,
    q_w_start: int = 0,
    q_w_end: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """3D-cube-tiled Neighborhood Attention (NATTEN non-causal semantics, dilation=1).

    Args:
        q, k, v: 6D CUDA tensors of shape ``(B, T, H, W, NH, HD)`` in BF16 or FP16.
        kernel_size: ``(kt, kh, kw)`` neighborhood sizes.
        scale: Attention scale factor. Defaults to ``HD ** -0.5``.
        q_w_start, q_w_end: Optional core query W slice ``[q_w_start, q_w_end)``
            for halo-skipped W-chunked attention. Output width is
            ``W_out = q_w_end - q_w_start``.
        out: Optional pre-allocated output tensor of shape ``(B, T, H, W_out, NH, HD)``.
    """
    if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1 or k.stride() != v.stride():
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()

    B, T, H, W, NH, HD = q.shape
    qs_b, qs_t, qs_h, qs_w, qs_n = q.stride(0), q.stride(1), q.stride(2), q.stride(3), q.stride(4)
    kvs_b, kvs_t, kvs_h, kvs_w, kvs_n = k.stride(0), k.stride(1), k.stride(2), k.stride(3), k.stride(4)

    assert HD in (16, 32, 64, 128), f"cube_na3d requires power-of-2 HD in (16, 32, 64, 128), got {HD}"

    kt = min(int(kernel_size[0]), T)
    kh = min(int(kernel_size[1]), H)
    kw = min(int(kernel_size[2]), W)

    if q_w_end is None:
        q_w_end = W
    W_out = q_w_end - q_w_start
    assert 0 <= q_w_start < q_w_end <= W

    if scale is None:
        scale = HD ** -0.5

    if out is None:
        out = torch.empty((B, T, H, W_out, NH, HD), device=q.device, dtype=q.dtype)

    os_b, os_t, os_h, os_w, os_n = out.stride(0), out.stride(1), out.stride(2), out.stride(3), out.stride(4)

    qt, qh, qw, kh_step, kw_step = _choose_tile_config(kt, kh, kw, T, H, W_out)

    n_t_blks = triton.cdiv(T, qt)
    n_h_blks = triton.cdiv(H, qh)
    n_w_blks = triton.cdiv(W_out, qw)

    grid = (n_w_blks * n_h_blks, n_t_blks, B * NH)

    with torch.cuda.device(q.device):
        _cube_na3d_kernel[grid](
            q, k, v, out,
            T, H, W,
            q_w_start, W_out, NH,
            qs_b, qs_t, qs_h, qs_w, qs_n,
            kvs_b, kvs_t, kvs_h, kvs_w, kvs_n,
            os_b, os_t, os_h, os_w, os_n,
            float(scale * _LOG2E),
            n_h_blks, n_w_blks,
            KT=kt,
            KH=kh,
            KW=kw,
            QT=qt,
            QH=qh,
            QW=qw,
            KH_STEP=kh_step,
            KW_STEP=kw_step,
            HD=HD,
            num_warps=4,
            num_stages=2,
        )
    return out


# ---------------------------------------------------------------------------
# 1. Vectorized W-slab cut + left-halo stitch + FP32 RMSNorm + optional AdaLN
#    Processes BLOCK_TOK tokens per CTA so norm_w/scale/shift are loaded once.
# ---------------------------------------------------------------------------
@triton.jit
def _wslab_rmsnorm_adaln_kernel(
    x_ptr,
    lh_ptr,
    norm_w_ptr,
    scale_ptr,
    shift_ptr,
    y_ptr,
    n_toks,
    T,
    H,
    W,
    ext_w,
    slab_start,
    lh_len,
    HAS_LH: tl.constexpr,
    HAS_ADALN: tl.constexpr,
    BLOCK_TOK: tl.constexpr,
    C: tl.constexpr,
    EPS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tok = pid * BLOCK_TOK + tl.arange(0, BLOCK_TOK)
    valid = tok < n_toks
    tok_safe = tl.minimum(tok, n_toks - 1)

    ew = (tok_safe % ext_w).to(tl.int32)
    bth = tok_safe // ext_w
    offs_c = tl.arange(0, C)

    if HAS_LH:
        use_lh = ew < lh_len
        lh_offs = (bth * lh_len + tl.minimum(ew, lh_len - 1))[:, None] * C + offs_c[None, :]
        x_offs = (bth * W + (slab_start + ew))[:, None] * C + offs_c[None, :]
        v_lh = tl.load(lh_ptr + lh_offs, mask=(valid & use_lh)[:, None], other=0.0).to(tl.float32)
        v_x = tl.load(x_ptr + x_offs, mask=(valid & (~use_lh))[:, None], other=0.0).to(tl.float32)
        v = tl.where(use_lh[:, None], v_lh, v_x)
    else:
        x_offs = (bth * W + (slab_start + ew))[:, None] * C + offs_c[None, :]
        v = tl.load(x_ptr + x_offs, mask=valid[:, None], other=0.0).to(tl.float32)

    w_norm = tl.load(norm_w_ptr + offs_c).to(tl.float32)
    mean_sq = tl.sum(v * v, axis=1) * (1.0 / C)
    inv_rms = tl.rsqrt(mean_sq + EPS)
    out = v * inv_rms[:, None] * w_norm[None, :]

    if HAS_ADALN:
        b = bth // (T * H)
        sc = tl.load(scale_ptr + b[:, None] * C + offs_c[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        sh = tl.load(shift_ptr + b[:, None] * C + offs_c[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        out = out * (1.0 + sc) + sh

    dst_offs = tok_safe[:, None] * C + offs_c[None, :]
    tl.store(y_ptr + dst_offs, out.to(y_ptr.dtype.element_ty), mask=valid[:, None])


# ---------------------------------------------------------------------------
# 2. Vectorized Q/K FP32 RMSNorm + attn_scale + 3D interleaved RoPE + Q/K/V split
#    Processes BLOCK_TOK tokens x ALL heads per CTA with 100% coalesced loads/stores
#    via tl.reshape + tl.split/tl.join (zero stride-2 memory transactions!).
# ---------------------------------------------------------------------------
@triton.jit
def _qkv_norm_rope3d_kernel(
    qkv_ptr,
    q_norm_w_ptr,
    k_norm_w_ptr,
    cos_t_ptr,
    sin_t_ptr,
    cos_h_ptr,
    sin_h_ptr,
    cos_w_ptr,
    sin_w_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    n_toks,
    T,
    H,
    ext_w,
    slab_start,
    attn_scale,
    BLOCK_TOK: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_D: tl.constexpr,
    DT_HALF: tl.constexpr,
    DH_HALF: tl.constexpr,
    DW_HALF: tl.constexpr,
    EPS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tok = pid * BLOCK_TOK + tl.arange(0, BLOCK_TOK)
    valid = tok < n_toks
    tok_safe = tl.minimum(tok, n_toks - 1)

    ew = (tok_safe % ext_w).to(tl.int32)
    bth = tok_safe // ext_w
    h = (bth % H).to(tl.int32)
    t = ((bth // H) % T).to(tl.int32)
    gw = slab_start + ew

    # Load 3D axis RoPE cos/sin ONCE for these BLOCK_TOK tokens and reuse across all heads
    j = tl.arange(0, HALF_D)
    is_t = j < DT_HALF
    is_h = (j >= DT_HALF) & (j < DT_HALF + DH_HALF)
    j_t = tl.where(is_t, j, 0)
    j_h = tl.where(is_h, j - DT_HALF, 0)
    j_w = tl.where(~(is_t | is_h), j - (DT_HALF + DH_HALF), 0)

    c_t = tl.load(cos_t_ptr + t[:, None] * DT_HALF + j_t[None, :])
    s_t = tl.load(sin_t_ptr + t[:, None] * DT_HALF + j_t[None, :])
    c_h = tl.load(cos_h_ptr + h[:, None] * DH_HALF + j_h[None, :])
    s_h = tl.load(sin_h_ptr + h[:, None] * DH_HALF + j_h[None, :])
    c_w = tl.load(cos_w_ptr + gw[:, None] * DW_HALF + j_w[None, :])
    s_w = tl.load(sin_w_ptr + gw[:, None] * DW_HALF + j_w[None, :])

    c = tl.where(is_t[None, :], c_t, tl.where(is_h[None, :], c_h, c_w))
    s = tl.where(is_t[None, :], s_t, tl.where(is_h[None, :], s_h, s_w))

    # Load Q/K RMSNorm weights ONCE (contiguous [HEAD_DIM])
    d_off = tl.arange(0, HEAD_DIM)
    qw = tl.load(q_norm_w_ptr + d_off).to(tl.float32)
    kw = tl.load(k_norm_w_ptr + d_off).to(tl.float32)

    dim: tl.constexpr = NUM_HEADS * HEAD_DIM
    base_qkv = tok_safe * (3 * dim)
    base_out = tok_safe * dim

    for head in tl.static_range(NUM_HEADS):
        h_off = head * HEAD_DIM
        out_ptrs = (base_out + h_off)[:, None] + d_off[None, :]

        # --- Q: contiguous load -> FP32 RMSNorm + scale -> interleaved RoPE -> contiguous store ---
        q_in = tl.load(qkv_ptr + (base_qkv + h_off)[:, None] + d_off[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        q_rms = tl.rsqrt(tl.sum(q_in * q_in, axis=1) * (1.0 / HEAD_DIM) + EPS) * attn_scale
        q_normed = q_in * q_rms[:, None] * qw[None, :]
        qe, qo = tl.split(tl.reshape(q_normed, (BLOCK_TOK, HALF_D, 2)))
        q_rot = tl.reshape(tl.join(qe * c - qo * s, qe * s + qo * c), (BLOCK_TOK, HEAD_DIM))
        tl.store(q_out_ptr + out_ptrs, q_rot.to(q_out_ptr.dtype.element_ty), mask=valid[:, None])

        # --- K: contiguous load -> FP32 RMSNorm -> interleaved RoPE -> contiguous store ---
        k_in = tl.load(qkv_ptr + (base_qkv + dim + h_off)[:, None] + d_off[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        k_rms = tl.rsqrt(tl.sum(k_in * k_in, axis=1) * (1.0 / HEAD_DIM) + EPS)
        k_normed = k_in * k_rms[:, None] * kw[None, :]
        ke, ko = tl.split(tl.reshape(k_normed, (BLOCK_TOK, HALF_D, 2)))
        k_rot = tl.reshape(tl.join(ke * c - ko * s, ke * s + ko * c), (BLOCK_TOK, HEAD_DIM))
        tl.store(k_out_ptr + out_ptrs, k_rot.to(k_out_ptr.dtype.element_ty), mask=valid[:, None])

        # --- V: direct contiguous copy ---
        v_in = tl.load(qkv_ptr + (base_qkv + 2 * dim + h_off)[:, None] + d_off[None, :], mask=valid[:, None], other=0.0)
        tl.store(v_out_ptr + out_ptrs, v_in, mask=valid[:, None])


# ---------------------------------------------------------------------------
# 3. Vectorized RMSNorm + optional AdaLN for contiguous [N, C] MLP slices
# ---------------------------------------------------------------------------
@triton.jit
def _rmsnorm_adaln_flat_kernel(
    x_ptr,
    norm_w_ptr,
    scale_ptr,
    shift_ptr,
    y_ptr,
    n_rows,
    tokens_per_batch,
    HAS_ADALN: tl.constexpr,
    BLOCK_R: tl.constexpr,
    C: tl.constexpr,
    EPS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    valid = row < n_rows
    row_safe = tl.minimum(row, n_rows - 1)
    offs_c = tl.arange(0, C)

    v = tl.load(x_ptr + row_safe[:, None] * C + offs_c[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    w_norm = tl.load(norm_w_ptr + offs_c).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(v * v, axis=1) * (1.0 / C) + EPS)
    out = v * inv_rms[:, None] * w_norm[None, :]

    if HAS_ADALN:
        b = row_safe // tokens_per_batch
        sc = tl.load(scale_ptr + b[:, None] * C + offs_c[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        sh = tl.load(shift_ptr + b[:, None] * C + offs_c[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        out = out * (1.0 + sc) + sh

    tl.store(y_ptr + row_safe[:, None] * C + offs_c[None, :], out.to(y_ptr.dtype.element_ty), mask=valid[:, None])


# ---------------------------------------------------------------------------
# 4. Vectorized SiLU(gate) * up on packed [N, 2 * HIDDEN] -> [N, HIDDEN]
# ---------------------------------------------------------------------------
@triton.jit
def _silu_mul_packed_kernel(
    gu_ptr,
    out_ptr,
    n_rows,
    HIDDEN: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_r = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)

    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = (rows[:, None] < n_rows) & (cols[None, :] < HIDDEN)

    base_in = rows[:, None] * (2 * HIDDEN)
    g = tl.load(gu_ptr + base_in + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    u = tl.load(gu_ptr + base_in + HIDDEN + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    y = (g * tl.sigmoid(g)) * u
    tl.store(out_ptr + rows[:, None] * HIDDEN + cols[None, :], y.to(out_ptr.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# Launchers: tensors in, one kernel run
# ---------------------------------------------------------------------------

def norm_slab(x, halo, weight, scale, shift, out, start, eps):
    """out = norm(x) * (1 + scale) + shift for the columns start.. of x [B, T, H, W, C], as many as `out` has. The first columns come
    from `halo` when it is given: x itself was already changed there."""
    b, t, h, w, c = x.shape
    ext, block, tokens = out.shape[3], 8 if c <= 512 else 4, out.numel() // c
    _wslab_rmsnorm_adaln_kernel[(triton.cdiv(tokens, block),)](
        x, x if halo is None else halo, weight, scale, shift, out, tokens, t, h, w, ext, start, 0 if halo is None else halo.shape[3],
        HAS_LH=halo is not None, HAS_ADALN=True, BLOCK_TOK=block, C=c, EPS=eps, num_warps=4)


def split_and_turn(qkv, q_weight, k_weight, tables, q, k, v, start, scale, eps):
    """qkv [B, T, H, W, 3C] -> normed and rotated q, k and plain v [B, T, H, W, heads, head_dim]. `tables` are the cosines and sines of
    the frame, row and column angles, [positions, pairs] each; `start` is the slab's first column."""
    b, t, h, ext, heads, head_dim = q.shape
    tokens = b * t * h * ext
    frames, _, rows, _, columns, _ = tables
    _qkv_norm_rope3d_kernel[(triton.cdiv(tokens, 16),)](
        qkv, q_weight, k_weight, *tables, q, k, v, tokens, t, h, ext, start, scale,
        BLOCK_TOK=16, NUM_HEADS=heads, HEAD_DIM=head_dim, HALF_D=head_dim // 2,
        DT_HALF=frames.shape[1], DH_HALF=rows.shape[1], DW_HALF=columns.shape[1], EPS=eps, num_warps=4)


def norm_flat(x, weight, scale, shift, out, eps):
    """norm_slab for rows [N, C] of one batch entry."""
    rows, c = x.shape
    block = 8 if c <= 512 else 4
    _rmsnorm_adaln_flat_kernel[(triton.cdiv(rows, block),)](
        x, weight, scale, shift, out, rows, rows, HAS_ADALN=True, BLOCK_R=block, C=c, EPS=eps, num_warps=4)


def gate(pairs, out):
    """[N, 2 * hidden] -> silu(first half) * second half."""
    rows, hidden = out.shape
    block = 512 if hidden >= 512 else triton.next_power_of_2(hidden)
    _silu_mul_packed_kernel[(triton.cdiv(rows, 8), triton.cdiv(hidden, block))](
        pairs, out, rows, HIDDEN=hidden, BLOCK_R=8, BLOCK_H=block, num_warps=4)
