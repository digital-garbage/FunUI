"""Several cards running one denoiser step together: sequence parallel, Ulysses style.

The packed token sequence is cut into one piece per card. Everything that works token by token (norms, the modulation, the
projections, rope, the feed-forward) runs on each card's own piece. Attention is the one place where tokens meet, so there
each card trades pieces: it sends every other card that card's share of the heads for its own tokens, and gets back all tokens
for its own share of the heads. Each card then runs ordinary attention over the whole sequence for its heads, and the result
is traded back the same way. Two exchanges happen around each block's attention (q, k and v travel together).

Every card holds a full copy of the blocks, so there is no weight traffic at all. A head count that does not divide evenly by
the number of cards is fine: the groups are only a head apart in size.

The cards are driven by one thread each in this process; the exchanges are plain device-to-device copies between two barriers,
so no collective library is needed and the same code runs on CPU "cards" in the tests.
"""

import contextlib
import threading
import traceback
from typing import List, Sequence, Tuple

import torch
import torch.nn.functional as F

from backend.hooks import row_offset

from . import dit

__all__ = ["split_evenly", "local_segments", "run_blocks", "device_of"]


def split_evenly(total: int, parts: int) -> List[Tuple[int, int]]:
    """[(start, stop)] of `parts` pieces of `total` that differ by at most one."""
    base, extra = divmod(total, parts)
    out, at = [], 0
    for i in range(parts):
        size = base + (1 if i < extra else 0)
        out.append((at, at + size))
        at += size
    return out


def local_segments(segments: Sequence, lo: int, hi: int) -> list:
    """The modulation segments (start, stop, row) cut to the tokens [lo, hi) and moved so that lo is 0."""
    out = []
    for a, b, row in segments:
        s, e = max(a, lo), min(b, hi)
        if s >= e:
            continue
        if torch.is_tensor(row) and row.dim() > 0 and row.shape[0] == b - a:
            row = row[s - a:e - a]                         # one mod row per token
        out.append((s - lo, e - lo, row))
    return out


class _Exchange:
    """The mailbox the cards trade through, with a barrier on each side of a trade."""

    def __init__(self, n):
        self.n = n
        self.barrier = threading.Barrier(n)
        self.box = {}

    def trade(self, rank: int, pieces: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        """Gives pieces[j] to card j; returns what every card gave this one, in card order."""
        for j, piece in enumerate(pieces):
            self.box[(rank, j)] = piece
        self.barrier.wait()
        got = [self.box[(j, rank)] for j in range(self.n)]
        got = [g if g.device == pieces[rank].device else g.to(pieces[rank].device, non_blocking=True) for g in got]
        self.barrier.wait()
        for j in range(self.n):                                  # each card takes back its own entries, after every card has read: a card
            del self.box[(rank, j)]                              # that runs ahead into the next trade never meets a clear
        return got


def _rank_loop(rank, n, devices, blocks, h, t_emb, mod_segments, rope, attend, base_info, bounds, heads_cut, ex, out, errors, check, grad, supply):
    try:
        with torch.set_grad_enabled(grad), _on(devices[rank]), row_offset(bounds[rank][0]):             # both are per thread: a new thread starts with grad on and the default card
            _rank_work(rank, n, devices, blocks, h, t_emb, mod_segments, rope, attend, base_info, bounds, heads_cut, ex, out, check, supply)
    except BaseException as exc:                                           # noqa: BLE001 -- handed to the caller; the barrier is broken so the other cards stop too
        traceback.clear_frames(exc.__traceback__)                          # the frames hold this card's big tensors; the error must not keep them alive
        errors[rank] = exc
        ex.barrier.abort()


def _on(device):
    return torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()


def _rank_work(rank, n, devices, blocks, h, t_emb, mod_segments, rope, attend, base_info, bounds, heads_cut, ex, out, check, supply):
    dev = devices[rank]
    lo, hi = bounds[rank]
    x = h[lo:hi].to(dev).clone()
    t = t_emb.to(dev)
    segs = [(a, b, row.to(dev) if torch.is_tensor(row) else row) for a, b, row in local_segments(mod_segments, lo, hi)]
    c, s = rope
    local_rope = (c[:, lo:hi].to(dev), s[:, lo:hi].to(dev))
    h0, h1 = heads_cut[rank]
    for i, blk in enumerate(blocks):
        if rank == 0 and check is not None:
            check()
        if supply is not None:
            supply.enter(i)                                           # an offloaded block arrives on this card here
        att = blk.attn
        heads, hd = att.heads, att.head_dim
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = blk.adaln_proj(t)
        y = dit._mod_scale_shift(blk.norm1(x), shift_a, scale_a, segs)
        q, k, v = att.qkv_proj(y).split(heads * hd, dim=-1)
        sl = x.shape[0]
        q = dit._rms_rope(q.reshape(1, sl, heads, hd), att.q_norm.weight, att.q_norm.eps, local_rope)[0]
        k = dit._rms_rope(k.reshape(1, sl, heads, hd), att.k_norm.weight, att.k_norm.eps, local_rope)[0]
        v = v.reshape(sl, heads, hd)
        qkv = torch.stack((q, k, v))                                  # [3, S_r, heads, hd]
        got = ex.trade(rank, [qkv[:, :, a:b].contiguous() for a, b in heads_cut])
        full = torch.cat(got, dim=1)                                  # [3, S, heads_r, hd], tokens in card order
        qq, kk, vv = (full[j].transpose(0, 1).unsqueeze(0) for j in range(3))     # [1, heads_r, S, hd]
        if attend is None:
            o = F.scaled_dot_product_attention(qq, kk, vv)
        else:
            info = dict(base_info, heads=h1 - h0, head_offset=h0, all_heads=heads, head_dim=hd, block_index=i, attn=att, x=None)
            o = attend(qq, kk, vv, info)
        o = o[0].transpose(0, 1)                                      # [S, heads_r, hd]
        back = ex.trade(rank, [o[a:b].contiguous() for a, b in bounds])
        o = torch.cat(back, dim=1).reshape(sl, heads * hd)            # [S_r, heads*hd], heads in card order
        x = dit._mod_gate(x, gate_a, att.out_proj(o), segs)
        y = dit._mod_scale_shift(blk.norm2(x), shift_m, scale_m, segs)
        x = dit._mod_gate(x, gate_m, blk.mlp(y), segs)
        if supply is not None:
            supply.leave(i)
    out[rank] = x


def device_of(module):
    for t in (*module.parameters(), *module.buffers()):
        return t.device
    raise ValueError("a block with no tensors")


def run_blocks(replicas: Sequence, h, t_emb, mod_segments, rope, attend=None, base_info=None, check=None, devices=None, supplies=None):
    """Runs the blocks over the packed sequence `h` [S, hidden] on every card at once and returns the result on h's device.

    replicas: one block list per card (each already on its card); the first card's list is the model's own.
    rope: (cos, sin) for the whole sequence, [1, S, 1, half]. attend: the usual attention hook, called once per block per card
    with that card's heads (info["head_offset"], info["heads"], info["all_heads"]) over the whole sequence.
    supplies: per card None or an object with enter(i) and leave(i), called around block i (how offloaded blocks reach the card).
    """
    n = len(replicas)
    devices = list(devices) if devices is not None else [device_of(r[0]) for r in replicas]
    heads = replicas[0][0].attn.heads
    if n > heads:
        raise ValueError(f"{n} cards for {heads} attention heads")
    bounds = split_evenly(h.shape[0], n)
    heads_cut = split_evenly(heads, n)
    ex = _Exchange(n)
    out, errors = [None] * n, [None] * n
    threads = [threading.Thread(target=_rank_loop, daemon=True,
                                args=(r, n, devices, replicas[r], h, t_emb, mod_segments, rope, attend, base_info or {}, bounds,
                                      heads_cut, ex, out, errors, check, torch.is_grad_enabled(),
                                      supplies[r] if supplies else None))
               for r in range(n)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    real = [e for e in errors if e is not None and not isinstance(e, threading.BrokenBarrierError)]
    if real:
        raise real[0]
    if any(e is not None for e in errors):
        raise RuntimeError("the cards lost step with each other")
    return torch.cat([o.to(h.device) for o in out])
