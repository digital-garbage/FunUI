"""The last stage of the LTX 2.5 video decoder through window_kernels.py: the same numbers as diffusion_decoder.py's PaintingBlock
up to rounding, in about half the time and much less room. The picture is worked in strips of columns; each strip reads what it
needs of its neighbours as it was before the block, so no seam can show.

The strips and the order of the work follow ComfyUI-LTX-Fast-DiffVAE by WhatDreamsCost (GPL-3.0).
"""

import torch
import torch.nn.functional as F

__all__ = ["usable", "attend", "feed"]

EPS = 1e-6
TOKENS_AT_ONCE = 131072


def kernels():
    from . import window_kernels
    return window_kernels


def usable(x, head_dim) -> bool:
    """Whether the kernels can run this: an NVIDIA card, half precision and an installed Triton."""
    c = x.shape[-1]
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16) or c & (c - 1) or head_dim not in (16, 32, 64, 128):
        return False
    try:
        kernels()
    except ImportError:
        return False
    return True


def free_room(device) -> int:
    """What new tensors can take: the card's free room and what PyTorch holds without using it."""
    if device.type != "cuda":
        return 1 << 62
    free, _total = torch.cuda.mem_get_info(device)
    return free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


def strips(width, window, volume, room) -> list:
    """The (first, end) columns of each strip: as few strips as fit in `room` bytes, since columns read twice cost time. `volume` is
    the size of the whole picture; a strip needs six times its share of it."""
    most, halo = max(1, width // max(window, 16)), window // 2
    count = next((n for n in range(1, most) if 6 * volume * min(width, -(-width // n) + (2 * halo if n > 1 else 0)) / width <= room), most)
    edges = [width * i // count for i in range(count + 1)]
    return list(zip(edges, edges[1:]))


def turn_tables(sizes, head_dim, device):
    """Cosine and sine [positions, pairs] of the frame, row and column angles, in that order."""
    from .diffusion_decoder import _rope_tables
    out = []
    for table in _rope_tables(sizes, head_dim, device):
        out += [table[..., 0, 0].contiguous(), table[..., 1, 0].contiguous()]
    return out


def attend(x, block, scale, shift, room=None):
    """x += attention(norm1(x) * (1 + scale) + shift), in place. x is [1, T, H, W, C]."""
    run, attn = kernels(), block.attn
    b, t, h, w, c = x.shape
    window = [min(k, s) for k, s in zip(attn.window, (t, h, w))]
    halo = window[2] // 2
    room = free_room(x.device) * 0.8 if room is None else room
    parts = strips(w, window[2], x.numel() * x.element_size(), room)
    weight, q_weight, k_weight = (m.weight.to(x).contiguous() for m in (block.norm1, attn.q_norm, attn.k_norm))
    scale, shift = scale.contiguous().view(-1), shift.contiguous().view(-1)
    tables = turn_tables((t, h, w), attn.head_dim, x.device)
    spans = [(0 if i == 0 else first - halo, w if i == len(parts) - 1 else end + halo) for i, (first, end) in enumerate(parts)]
    widest = max(end - first for first, end in spans)
    q_all, k_all, v_all = (x.new_empty(b * t * h * widest * c) for _ in range(3))
    kept = None
    for i, ((first, end), (low, high)) in enumerate(zip(parts, spans)):
        ext = high - low
        size = b * t * h * ext * c
        coming = x[:, :, :, end - halo:end].contiguous() if i < len(parts) - 1 and halo else None      # as they are before this strip changes them
        normed = q_all[:size].view(b, t, h, ext, c)               # q's room is free until q is made
        run.norm_slab(x, kept, weight, scale, shift, normed, low, EPS)
        kept = coming
        qkv = attn.qkv(normed)
        q, k, v = (whole[:size].view(b, t, h, ext, attn.heads, attn.head_dim) for whole in (q_all, k_all, v_all))
        run.split_and_turn(qkv, q_weight, k_weight, tables, q, k, v, low, attn.head_dim ** -0.5, EPS)
        del qkv
        out = run.cube_na3d(q, k, v, window, scale=1.0, q_w_start=first - low, q_w_end=end - low)
        x[:, :, :, first:end] += attn.proj(out.reshape(b, t, h, end - first, c))
        del out
    return x


def feed(x, block, scale, shift):
    """x += mlp(norm2(x) * (1 + scale) + shift), in place, a few frames at a time."""
    run, mlp = kernels(), block.mlp
    b, t, h, w, c = x.shape
    weight = block.norm2.weight.to(x).contiguous()
    both = torch.cat((mlp.w_gate.weight, mlp.w_up.weight)).to(x)
    scale, shift = scale.contiguous().view(-1), shift.contiguous().view(-1)
    step = max(1, TOKENS_AT_ONCE // (h * w))
    normed, gated = x.new_empty(min(t, step) * h * w, c), x.new_empty(min(t, step) * h * w, both.shape[0] // 2)
    for t0 in range(0, t, step):
        part = x[:, t0:t0 + step]
        rows = part.numel() // c
        run.norm_flat(part.reshape(rows, c), weight, scale, shift, normed[:rows], EPS)
        run.gate(F.linear(normed[:rows], both), gated[:rows])
        part += mlp.w_down(gated[:rows]).view(part.shape)
    return x
