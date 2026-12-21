"""RoLA attention for the picture rows: a block-sparse part plus a low-rank linear part, mixed by a learned per-head gate.

Per block the adapter brings `proj_q`, `proj_k` [128, 128], `gate_proj` [1, 128] and `gate_bias` [heads] (1.65M weights in all).
The picture's queries from chunk `dense_chunks` on attend like this; everything before them (text, audio, references, the first
chunks) stays exact attention.

* sparse part: queries and keys of the picture are cut into blocks of 64 rows; a block of queries keeps the `ratio` best key blocks
  (mean query against mean key), always its own block, and always every row that is not picture (text, sound, references).
* low-rank part: q and k (normalised, before rope) go through the 128x128 layers and SiLU, are rotated with the model's own rope,
  one summary `sum_j k_j v_j^T` is taken over every row, and `q^T C` is RMS-normalised.
* mix: out = sparse + gate * rms(sparse) * lowrank, gate = sigmoid(gate_proj(q) + gate_bias[head]).

The gate input and the rope span are the best reading of the file and the papers; no reference code was run against this.
"""

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from backend.attention import fit_bias

BLOCK = 64


@dataclass
class RolaWeights:
    proj_q: torch.Tensor       # [D, D]
    proj_k: torch.Tensor       # [D, D]
    gate_w: torch.Tensor       # [1, D]
    gate_b: torch.Tensor       # [heads]


def rotate(x, rope, inverse=False):
    """The model's split-half rope on [1, H, S, D] with rope = (cos, sin), each [1, S, 1, half]; `inverse` undoes it."""
    c, s = (t.permute(0, 2, 1, 3).to(x.dtype) for t in rope)
    half = c.shape[-1]
    x1, x2 = x[..., :half], x[..., half:2 * half]
    if inverse:
        s = -s
    return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s, x[..., 2 * half:]), dim=-1)


def sparse_rows(q, k, v, fixed_k, fixed_v, first, block=BLOCK, ratio=0.1, group=8, fixed_bias=None):
    """Block-sparse attention for picture queries. q, k, v: [H, N, D] (the picture's rows, one block grid from row 0);
    fixed_k / fixed_v: [H, L, D] rows every query sees, `fixed_bias` [L] what weighted words add to them. Queries of blocks `first` on are answered; returns [H, N - first*block, D]."""
    h, n, d = q.shape
    nb = math.ceil(n / block)
    pad = nb * block - n
    if pad:
        q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
    first = min(first, nb)
    qb, kb, vb = (t.reshape(h, nb, block, d) for t in (q, k, v))
    valid = torch.ones(nb * block, dtype=torch.bool, device=q.device)
    if pad:
        valid[n:] = False
    counts = valid.reshape(nb, block).sum(1).clamp(min=1).to(q.dtype)
    kmean = kb.sum(2) / counts[None, :, None]
    nq = nb - first
    if nq <= 0:
        return q.new_zeros(h, 0, d)
    qmean = qb[:, first:].mean(2)
    scores = torch.einsum("hqd,hkd->hqk", qmean.float(), kmean.float())
    own = torch.arange(first, nb, device=q.device)
    scores[:, torch.arange(nq, device=q.device), own] = float("inf")           # a block always sees itself
    keep = min(nb, max(1, math.ceil(ratio * nb)))
    idx = scores.topk(keep, dim=-1).indices                                      # [H, nq, keep]
    out = q.new_empty(h, nq * block, d)
    heads = torch.arange(h, device=q.device)[:, None, None]
    for a in range(0, nq, group):
        sel = idx[:, a:a + group]                                                # [H, g, keep]
        g = sel.shape[1]
        kg = kb[heads, sel].reshape(h, g, keep * block, d)
        vg = vb[heads, sel].reshape(h, g, keep * block, d)
        mask = None
        if pad:
            ok = valid.reshape(nb, block)[sel].reshape(h, g, 1, keep * block)
            mask = torch.cat([torch.ones(h, g, 1, fixed_k.shape[1], dtype=torch.bool, device=q.device), ok], dim=-1)
        if fixed_bias is not None:
            bias = F.pad(fixed_bias, (0, keep * block)).expand(h, g, 1, -1)
            mask = bias if mask is None else bias.masked_fill(~mask, float("-inf"))
        if fixed_k.shape[1]:
            kg = torch.cat([fixed_k[:, None].expand(h, g, -1, d), kg], dim=2)
            vg = torch.cat([fixed_v[:, None].expand(h, g, -1, d), vg], dim=2)
        o = F.scaled_dot_product_attention(qb[:, first + a:first + a + g], kg, vg, attn_mask=mask)
        out[:, a * block:(a + g) * block] = o.reshape(h, g * block, d)
    return out[:, :n - first * block]


def low_rank(qn, kn, v, w, rope):
    """The linear part for every row. qn, kn: [1, H, S, D] normalised, before rope; v: [1, H, S, D]. Returns [1, H, S, D]."""
    dt = torch.float32
    qt = rotate(F.silu(F.linear(qn.to(dt), w.proj_q.to(dt))), rope)
    kt = rotate(F.silu(F.linear(kn.to(dt), w.proj_k.to(dt))), rope)
    summary = torch.einsum("bhsd,bhse->bhde", kt, v.to(dt))                       # one [D, D] per head over every row
    out = torch.einsum("bhsd,bhde->bhse", qt, summary)
    return F.rms_norm(out, (out.shape[-1],))


def gate(qn, w):
    """[1, H, S, 1] in 0..1."""
    return torch.sigmoid(F.linear(qn.float(), w.gate_w.float()) + w.gate_b.float()[None, :, None, None])


class Rola:
    """The `attend` function for a run: RoLA on the blocks the adapter has weights for, exact attention elsewhere."""

    def __init__(self, blocks, chunk_latents=5, dense_chunks=2, ratio=0.1, block=BLOCK):
        self.blocks = blocks                       # {block index: RolaWeights}
        self.chunk_latents = chunk_latents
        self.dense_chunks = dense_chunks
        self.ratio = ratio
        self.block = block

    def __call__(self, q, k, v, info):
        w = self.blocks.get(info.get("block_index"))
        layout = info.get("layout")
        rope = info.get("rope")
        decode = info.get("camera_decode")
        extra = info.get("extra_kv")                            # the stored keys and values of finished chunks: every query sees them
        ka, va_ = (torch.cat([k, extra[0]], dim=2), torch.cat([v, extra[1]], dim=2)) if extra is not None else (k, v)
        bias = info.get("key_bias")                            # weighted words
        if bias is not None:
            bias = fit_bias(bias, ka)
        if w is None or layout is None or rope is None:
            out = F.scaled_dot_product_attention(q, ka, va_, attn_mask=bias)
            return decode(out) if decode is not None else out
        va, vb, _ = next(s for s in layout.segments if s[2] == "video")
        _, _, lat_h, lat_w, _ = layout.signature
        chunk_rows = self.chunk_latents * (lat_h // 2) * (lat_w // 2)
        dense_rows = self.dense_chunks * chunk_rows
        first = math.ceil(dense_rows / self.block)
        if first * self.block >= vb - va:
            out = F.scaled_dot_product_attention(q, ka, va_, attn_mask=bias)
            return decode(out) if decode is not None else out
        out = torch.empty_like(q)
        cut = va + first * self.block                       # the rows from here on are answered by RoLA
        out[:, :, :cut] = F.scaled_dot_product_attention(q[:, :, :cut], ka, va_, attn_mask=bias)
        h = q.shape[1]
        fixed_k, fixed_v = k[0, :, :va], v[0, :, :va]
        if extra is not None:
            fixed_k, fixed_v = torch.cat([fixed_k, extra[0][0]], dim=1), torch.cat([fixed_v, extra[1][0]], dim=1)
        sparse = sparse_rows(q[0, :, va:vb], k[0, :, va:vb], v[0, :, va:vb], fixed_k, fixed_v, first,
                             self.block, self.ratio,
                             fixed_bias=None if bias is None else torch.cat([bias[0, 0, 0, :va], bias[0, 0, 0, k.shape[2]:]]))
        out[:, :, cut:vb] = sparse[None]
        if vb < q.shape[2]:
            out[:, :, vb:] = F.scaled_dot_product_attention(q[:, :, vb:], ka, va_, attn_mask=bias)
        if decode is not None:                                  # the softmax part ran under the camera encoding: map it back before the low-rank part is added
            out = decode(out)
        rq, rk, rv = info.get("raw_qkv", (q, k, v))              # the low-rank part reads the queries and keys as they were before the camera
        qn = rotate(rq, rope, inverse=True)
        kn = rotate(rk, rope, inverse=True)
        lr = low_rank(qn, kn, rv, w, rope)[:, :, cut:vb]
        g = gate(qn[:, :, cut:vb], w)
        sp = out[:, :, cut:vb]
        scale = sp.float().pow(2).mean(-1, keepdim=True).sqrt()
        out[:, :, cut:vb] = (sp.float() + g * scale * lr).to(q.dtype)
        return out
