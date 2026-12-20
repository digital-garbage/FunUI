"""C2S's spatiotemporal sparse attention: every picture token attends only to the picture tokens of a window around it (a_t frames by
a_s by a_s tokens), the way NATTEN's 3D neighbourhood attention does (the window is shifted inwards at the edges, so it always holds
the same number of tokens). Text, sound, references and other condition rows attend to everything and are attended by everything.

On a card the window is a block mask for PyTorch's flex attention (compiled once per process, the mask once per grid and window);
elsewhere (tests) a dense mask with scaled dot-product attention gives the same numbers.
"""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

_FLEX = {"fn": None, "masks": {}}


def picture_coords(layout, device) -> torch.Tensor:
    """[S, 3] (frame, row, column) token index of every row of the target picture, -1 for every other row."""
    h, w = layout.signature[2] // 2, layout.signature[3] // 2
    out = torch.full((layout.seq_len, 3), -1, dtype=torch.int32)
    for start, stop, kind in layout.segments:
        if kind == "video":
            idx = torch.arange(stop - start)
            out[start:stop, 0] = (idx // (h * w)).int()
            out[start:stop, 1] = ((idx // w) % h).int()
            out[start:stop, 2] = (idx % w).int()
    return out.to(device)


def _starts(pos, n: int, a: int):
    """First index of the window of size a around pos on an axis of n (shifted inwards at the edges)."""
    return (pos - a // 2).clamp(min=0).clamp(max=max(0, n - a))


def dense_mask(coords: torch.Tensor, sizes, win) -> torch.Tensor:
    """[S, S] True where a query row may attend a key row."""
    pic = coords[:, 0] >= 0
    ok = torch.ones(coords.shape[0], coords.shape[0], dtype=torch.bool, device=coords.device)
    for axis in range(3):
        c = coords[:, axis].long()
        s = _starts(c, sizes[axis], win[axis])
        inside = (c[None, :] >= s[:, None]) & (c[None, :] < s[:, None] + win[axis])
        ok &= inside
    both = pic[:, None] & pic[None, :]
    return torch.where(both, ok, torch.ones_like(ok))


def _flex_mask(coords: torch.Tensor, sizes, win, key):
    from torch.nn.attention.flex_attention import create_block_mask
    got = _FLEX["masks"].get(key)
    if got is not None:
        return got
    ct, ch, cw = (coords[:, i].long() for i in range(3))
    st, sh, sw = (_starts(c, n, a) for c, n, a in zip((ct, ch, cw), sizes, win))
    at, ah, aw = win

    def mask_mod(b, h, q, k):
        pic = (ct[q] >= 0) & (ct[k] >= 0)
        near = ((ct[k] >= st[q]) & (ct[k] < st[q] + at) & (ch[k] >= sh[q]) & (ch[k] < sh[q] + ah)
                & (cw[k] >= sw[q]) & (cw[k] < sw[q] + aw))
        return ~pic | near

    n = coords.shape[0]
    mask = create_block_mask(mask_mod, B=None, H=None, Q_LEN=n, KV_LEN=n, device=coords.device, _compile=True)
    if len(_FLEX["masks"]) >= 8:
        _FLEX["masks"].clear()
    _FLEX["masks"][key] = mask
    return mask


def _flex():
    if _FLEX["fn"] is None:
        from torch.nn.attention.flex_attention import flex_attention
        _FLEX["fn"] = torch.compile(flex_attention, dynamic=False)
    return _FLEX["fn"]


def attend(q, k, v, layout, win: Tuple[int, int, int], dense: bool = False):
    """Attention of q, k, v [B, heads, S, D] with the picture tokens limited to the window `win` (frames, rows, columns in tokens)."""
    sizes = (layout.signature[1], layout.signature[2] // 2, layout.signature[3] // 2)
    coords = picture_coords(layout, q.device)
    if dense or q.device.type != "cuda":
        mask = dense_mask(coords, sizes, win)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask[None, None])
    token = getattr(layout, "_window_token", None)
    if token is None:
        token = layout._window_token = object()               # one per layout object: a freed layout's address is never mistaken for it
    key = (token, layout.signature, getattr(layout, "full_t", None), tuple(win), str(q.device))
    fresh = key not in _FLEX["masks"]
    mask = _flex_mask(coords, sizes, win, key)
    out = _flex()(q, k, v, block_mask=mask)
    if fresh:
        _check(q, k, v, out, coords, sizes, win)
    return out


def _check(q, k, v, out, coords, sizes, win, rows: int = 256):
    """The kernel's answer for a few picture rows against plain attention with the same mask (cheap: those rows only). Raises when they
    differ, so the caller falls back to its usual attention for the rest of the run."""
    pic = torch.nonzero(coords[:, 0] >= 0).flatten()
    if pic.numel() == 0:
        return
    pick = pic[torch.linspace(0, pic.numel() - 1, min(rows, pic.numel()), device=pic.device).long()]
    sub = coords[pick]
    ok = torch.ones(pick.numel(), coords.shape[0], dtype=torch.bool, device=coords.device)
    for axis in range(3):
        c = coords[:, axis].long()
        start = _starts(sub[:, axis].long(), sizes[axis], win[axis])
        ok &= (c[None, :] >= start[:, None]) & (c[None, :] < start[:, None] + win[axis])
    ok |= (coords[:, 0] < 0)[None, :]
    want = F.scaled_dot_product_attention(q[:, :, pick], k, v, attn_mask=ok[None, None])
    got = out[:, :, pick]
    err = float((got.float() - want.float()).abs().max())
    scale = max(1.0, float(want.float().abs().max()))
    if not torch.isfinite(got).all() or err > 0.05 * scale:
        raise RuntimeError(f"the window kernel's answer differs from plain attention (largest difference {err:.3g})")


def covers(win: Optional[Tuple[int, int, int]], sizes) -> bool:
    """True when the window holds the whole grid (nothing to leave out: plain attention)."""
    return win is None or all(a >= n for a, n in zip(win, sizes))
