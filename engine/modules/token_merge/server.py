"""Token merging inside H3's blocks: the block is run here with the projections and the MLP on fewer rows, attention on all of them."""

import math

import torch
import torch.nn.functional as F

from engine.models.h3 import dit

KEEP_FIRST, KEEP_LAST = 2, 3
ALIGN = 128                  # rows the matrix kernels handle in one tile: an uneven count is where fast kernels go wrong


class Merge:
    """Which rows are kept and where every row's answer comes from. merge(t): rows -> kept rows (merged ones averaged in);
    unmerge(m): kept rows -> every row (a merged row gets its keeper's)."""

    def __init__(self, keep, src, dst_pos, n_rows):
        self.keep, self.src, self.dst_pos = keep, src, dst_pos
        where = torch.empty(n_rows, dtype=torch.long, device=keep.device)
        where[keep] = torch.arange(keep.numel(), device=keep.device)
        where[src] = dst_pos
        self.where = where
        count = torch.ones(keep.numel(), device=keep.device)
        count.index_add_(0, dst_pos, torch.ones(src.numel(), device=keep.device))
        self.count = count

    def merge(self, t):
        out = t[self.keep].float()
        out.index_add_(0, self.dst_pos, t[self.src].float())
        return (out / self.count.unsqueeze(-1)).to(t.dtype)

    def unmerge(self, m):
        return m[self.where]

    @property
    def saved(self):
        return self.src.numel() / max(1, self.where.numel())


_WINDOWS = {}


def _same_level(mod_segments, va, vb, device):
    """Each picture row's modulation row (its noise level), or None when all picture rows share one."""
    ids = None
    for a, b, row in mod_segments or ():
        if b <= va or a >= vb or not torch.is_tensor(row) or row.numel() <= 1:
            continue
        if ids is None:
            ids = torch.full((vb - va,), -1, dtype=torch.long, device=device)
        lo, hi = max(a, va), min(b, vb)
        ids[lo - va:hi - va] = row.reshape(-1)[lo - a:hi - a].to(device=device, dtype=torch.long)
    return ids


def windows_on(t, hp, wp, temporal, device):
    """windows(), made once per picture size and device: a size change (the second stage) makes it once more, not per block."""
    key = (t, hp, wp, bool(temporal), str(device))
    if key not in _WINDOWS:
        if len(_WINDOWS) > 8:
            _WINDOWS.clear()
        _WINDOWS[key] = windows(t, hp, wp, temporal).to(device)
    return _WINDOWS[key]


def windows(t, hp, wp, temporal):
    """Video row indices (relative to the segment start) as [windows, size]: 2x2 (x2 frames when `temporal`) blocks of whole windows only.
    Across frames, the first latent frame is left out: it is one picture alone (the others hold four each), so it is never paired."""
    first = 1 if temporal and t >= 3 else 0
    tw = 2 if temporal and t - first >= 2 else 1
    t2, h2, w2 = (t - first) // tw * tw, hp // 2 * 2, wp // 2 * 2
    idx = torch.arange(t * hp * wp).reshape(t, hp, wp)[first:first + t2, :h2, :w2]
    idx = idx.reshape(t2 // tw, tw, h2 // 2, 2, w2 // 2, 2).permute(0, 2, 4, 1, 3, 5)
    return idx.reshape(-1, tw * 4)


def plan(h, layout, amount, temporal, turn=0, mod_segments=None):
    """A Merge for the hidden rows `h` [S, D], or None when the picture rows are not whole frames."""
    seg = next(((a, b) for a, b, kind in layout.segments if kind == "video"), None)
    if seg is None:
        return None
    va, vb = seg
    _text, lat_t, lat_h, lat_w, _audio = layout.signature
    hp, wp = math.ceil(lat_h / 2), math.ceil(lat_w / 2)
    if lat_t * hp * wp != vb - va:
        return None
    win = windows_on(lat_t, hp, wp, temporal, h.device)
    if not win.numel():
        return None
    size = win.shape[1]
    keeper = turn % size                                            # which corner keeps changes from block to block
    dst = win[:, keeper] + va
    others = torch.cat([win[:, :keeper], win[:, keeper + 1:]], dim=1) + va      # [W, size-1]
    feats = F.normalize(h[va:vb].float(), dim=-1)
    sim = (feats[others - va] * feats[dst - va].unsqueeze(1)).sum(-1)           # [W, size-1]
    same = _same_level(mod_segments, va, vb, h.device)
    if same is not None:                                            # rows at another noise level (a kept first frame, a pinned key frame) never merge
        ok = same[others - va] == same[dst - va].unsqueeze(1)
        sim = sim.masked_fill(~ok, float("-inf"))
        others_ok = int(ok.sum())
    else:
        others_ok = others.numel()
    want = min(int(amount * (vb - va)), others_ok)
    if h.shape[0] >= 8 * ALIGN:
        want -= (want - h.shape[0]) % ALIGN                         # the merged rows stay a whole number of GPU tiles
    if want <= 0:
        return None
    top = sim.flatten().topk(want).indices
    src = others.flatten()[top]
    dst_of = dst.repeat_interleave(size - 1)[top]
    merged = torch.zeros(h.shape[0], dtype=torch.bool, device=h.device)
    merged[src] = True
    keep = (~merged).nonzero().flatten()
    pos = torch.full((h.shape[0],), -1, dtype=torch.long, device=h.device)
    pos[keep] = torch.arange(keep.numel(), device=h.device)
    return Merge(keep, src, pos[dst_of], h.shape[0])


def run_block(blk, x, st, amount, temporal, turn):
    """DiTBlock.forward with the projections and the MLP on the merged rows -> (x, merge), or (None, None) when nothing can merge."""
    t_emb, mod_segments, rope, attend, info = st["t_emb"], st["mod_segments"], st["rope"], st["attend"], st["info"]
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = blk.adaln_proj(t_emb)
    h = dit._mod_scale_shift(blk.norm1(x), shift_msa, scale_msa, mod_segments)
    m = plan(h, st["layout"], amount, temporal, turn, mod_segments)
    if m is None:
        return None, None
    a = blk.attn
    s = x.shape[0]
    q, k, v = m.unmerge(a.qkv_proj(m.merge(h))).split(a.heads * a.head_dim, dim=-1)
    v = v.reshape(s, a.heads, a.head_dim)
    q = dit._rms_rope(q.reshape(1, s, a.heads, a.head_dim), a.q_norm.weight, a.q_norm.eps, rope)
    k = dit._rms_rope(k.reshape(1, s, a.heads, a.head_dim), a.k_norm.weight, a.k_norm.eps, rope)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(0, 1).unsqueeze(0)
    out = F.scaled_dot_product_attention(q, k, v) if attend is None else attend(q, k, v, dict(info or {}, attn=a, x=h))
    out = out.transpose(1, 2).reshape(s, a.heads * a.head_dim)
    x = dit._mod_gate(x, gate_msa, m.unmerge(a.out_proj(m.merge(out))), mod_segments)
    h = dit._mod_scale_shift(blk.norm2(x), shift_mlp, scale_mlp, mod_segments)
    return dit._mod_gate(x, gate_mlp, m.unmerge(blk.mlp(m.merge(h))), mod_segments), m


def sample(run) -> None:
    s = run.settings
    amount, temporal = float(s.get("amount", 0.3)), bool(s.get("temporal", True))
    if not 0.0 < amount < 1.0:
        raise ValueError("Token merging: the merge amount is between 0 and 1.")
    net = run.model.denoiser
    count = len(net.blocks)
    live = {"calls": 0, "saved": 0.0, "skipped": 0}

    def hook(inner, i, x):
        st = getattr(net, "block_state", None)
        if not (KEEP_FIRST <= i < count - KEEP_LAST) or not st or st.get("layout") is None or type(net.blocks[i]) is not dit.DiTBlock:
            return inner(x)
        out, m = run_block(net.blocks[i], x.clone(), st, amount, temporal, i)
        if m is None:
            live["skipped"] += 1
            return inner(x)
        live["calls"] += 0 if state.probing else 1
        live["saved"] += 0 if state.probing else m.saved
        return out

    state = run.hooks.state
    run.hooks.add("block", hook)

    def report(i, x, denoised):
        if i + 1 < state.steps or not live["calls"]:
            return
        run.note(f"merged {100 * live['saved'] / live['calls']:.0f}% of the rows on average in {live['calls']} block call(s)"
                 + (f"; {live['skipped']} call(s) left whole (picture rows not whole frames)" if live["skipped"] else ""))
    run.hooks.add("step_after", report)
    run.note(f"merge amount {amount:g}{', across frames' if temporal else ''}, blocks {KEEP_FIRST}-{count - KEEP_LAST - 1}")
