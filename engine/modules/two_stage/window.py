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
    key = (id(layout), layout.signature, getattr(layout, "full_t", None), tuple(win), str(q.device))
    mask = _flex_mask(coords, sizes, win, key)
    return _flex()(q, k, v, block_mask=mask)


def covers(win: Optional[Tuple[int, int, int]], sizes) -> bool:
    """True when the window holds the whole grid (nothing to leave out: plain attention)."""
    return win is None or all(a >= n for a, n in zip(win, sizes))
