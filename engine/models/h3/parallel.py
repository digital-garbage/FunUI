"""Several cards running one denoiser step together: sequence parallel, Ulysses style.

The packed token sequence is cut into one piece per card. Everything that works token by token (norms, the modulation, the
projections, rope, the feed-forward) runs on each card's own piece. Attention is the one place where tokens meet, so there
each card trades pieces: it sends every other card that card's share of the heads for its own tokens, and gets back all tokens
for its own share of the heads. Each card then runs ordinary attention over the whole sequence for its heads, and the result
is traded back the same way. Two exchanges happen around each block's attention (q, k and v travel together).

Every card holds a full copy of the blocks, so there is no weight traffic at all. A head count that does not divide evenly by
the number of cards is fine: the groups are only a head apart in size.

One thread drives all the cards, phase by phase; the exchanges are plain copies on side streams (through pinned host memory where
the cards cannot reach each other), so no collective library is needed and the same code runs on CPU "cards" in the tests.
"""

import contextlib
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


def device_of(module):
    for t in (*module.parameters(), *module.buffers()):
        return t.device
    raise ValueError("a block with no tensors")


class _Card:
    """What one card holds between the phases of a block."""

    def __init__(self, rank, device, blocks, supply, h, t_emb, mod_segments, rope, bounds):
        lo, hi = bounds[rank]
        self.rank, self.dev, self.blocks, self.supply, self.lo = rank, device, blocks, supply, lo
        with _on(device):
            self.x = h[lo:hi].to(device).clone()
            self.t = t_emb.to(device)
            self.segs = [(a, b, row.to(device) if torch.is_tensor(row) else row) for a, b, row in local_segments(mod_segments, lo, hi)]
            c, s = rope
            self.rope = (c[:, lo:hi].to(device), s[:, lo:hi].to(device))
        self.mods = None
        self.inbox = [None] * len(bounds)                 # per sending card: its tokens for this card's heads (q, k, v)
        self.outbox = [None] * len(bounds)                # per sending card: this card's tokens for that card's heads (attention output)

    def at(self):
        """The card and the row offset this card's calls run under."""
        stack = contextlib.ExitStack()
        stack.enter_context(_on(self.dev))
        stack.enter_context(row_offset(self.lo))
        return stack


_STREAMS = {}                                                    # card -> its side stream for the trade


def _side(device):
    got = _STREAMS.get(device)
    if got is None:
        got = _STREAMS[device] = torch.cuda.Stream(device)
    return got


class _Link:
    """The trade between cards. On CUDA every piece travels on side streams, so a card keeps computing while its pieces leave and
    arrive; between cards that cannot reach each other's memory the piece is staged in pinned host memory (card to host on the
    sender's side stream, host to card on the receiver's), so both legs are real asynchronous copies on the copy engines. A plain
    `.to(other card)` there is staged by the driver on the compute stream instead, and holds both cards up."""

    def __init__(self, devices):
        self.cuda = all(d.type == "cuda" for d in devices)
        self.direct = {}
        if self.cuda:
            for a in devices:
                for b in devices:
                    if a != b:
                        self.direct[(a, b)] = torch.cuda.can_device_access_peer(a.index, b.index)

    def send(self, piece, dst):
        """`piece` (queued on its card's compute stream) copied to card `dst` -> (the copy, the event dst's compute must wait for
        before it reads the copy, or None). Nothing waits here: the receiving card keeps computing until it calls `take`."""
        src = piece.device
        if src == dst:
            return piece, None
        if not self.cuda:
            return piece.to(dst), None
        out, inn = _side(src), _side(dst)
        out.wait_stream(torch.cuda.current_stream(src))
        piece.record_stream(out)
        if self.direct[(src, dst)]:
            with torch.cuda.stream(inn), torch.cuda.stream(out):          # both cards' current streams are the side ones here
                got = torch.empty(piece.shape, dtype=piece.dtype, device=dst)
                got.copy_(piece, non_blocking=True)
        else:
            host = torch.empty(piece.shape, dtype=piece.dtype, pin_memory=True)
            with torch.cuda.stream(out):
                host.copy_(piece, non_blocking=True)
            inn.wait_stream(out)
            with torch.cuda.stream(inn):
                got = host.to(dst, non_blocking=True)
        got.record_stream(torch.cuda.current_stream(dst))
        return got, inn.record_event()

    @staticmethod
    def take(box) -> list:
        """The tensors of an inbox, once the card's compute stream waits for each of them."""
        out = []
        for got, event in box:
            if event is not None:
                torch.cuda.current_stream(got.device).wait_event(event)
            out.append(got)
        return out


def _on(device):
    return torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()


def _verified(on: bool, i: int, phase: str, card):
    """After a phase on `card`: wait for the card when this block is being verified, and say where an error came from."""
    if on and card.dev.type == "cuda":
        try:
            torch.cuda.synchronize(card.dev)
        except Exception as exc:                              # noqa: BLE001 -- re-raised with its place
            raise RuntimeError(f"CUDA error in block {i}, {phase}, on {card.dev}: {exc}") from exc


def run_blocks(replicas: Sequence, h, t_emb, mod_segments, rope, attend=None, base_info=None, check=None, devices=None, supplies=None, verify=0):
    """Runs the blocks over the packed sequence `h` [S, hidden] on every card at once and returns the result on h's device.

    replicas: one block list per card (each already on its card); the first card's list is the model's own.
    rope: (cos, sin) for the whole sequence, [1, S, 1, half]. attend: the usual attention hook, called once per block per card
    with that card's heads (info["head_offset"], info["heads"], info["all_heads"]) over the whole sequence.
    supplies: per card None or an object with enter(i) and leave(i), called around block i (how offloaded blocks reach the card).

    One thread drives every card: each phase of a block is started on all cards one after the other, and since a card's work is
    queued and runs while the next card is being started, they compute at the same time. Each card sends its pieces the moment they
    are made, on side streams (see _Link), and a card waits for a piece only where it reads it, so no card waits for another card's
    later work. (Separate threads were tried first and tripped over the kernel libraries, which keep per-thread state; the one kernel
    library whose state belongs to a card is handed to that card's own thread, see backend.card_threads.)
    """
    n = len(replicas)
    devices = list(devices) if devices is not None else [device_of(r[0]) for r in replicas]
    heads = replicas[0][0].attn.heads
    if n > heads:
        raise ValueError(f"{n} cards for {heads} attention heads")
    bounds = split_evenly(h.shape[0], n)
    heads_cut = split_evenly(heads, n)
    base_info = dict(base_info or {})
    motion_block = base_info.pop("motion_block", None)
    link = _Link(devices)
    cards = [_Card(r, devices[r], replicas[r], supplies[r] if supplies else None, h, t_emb, mod_segments, rope, bounds) for r in range(n)]
    for i in range(len(replicas[0])):
        if check is not None:
            check()
        # 1. every card: its own tokens through the norm, the modulation, q/k/v and rope
        for card in cards:
            with card.at():
                if card.supply is not None:
                    card.supply.enter(i)                                  # an offloaded block arrives on this card here
                if motion_block is not None:
                    motion_block(i, card.x, base_info["layout"], bounds[card.rank][0])
                blk = card.blocks[i]
                att = blk.attn
                hds, hd = att.heads, att.head_dim
                card.mods = blk.adaln_proj(card.t)
                shift_a, scale_a = card.mods[0], card.mods[1]
                y = dit._mod_scale_shift(blk.norm1(card.x), shift_a, scale_a, card.segs)
                q, k, v = att.qkv_proj(y).split(hds * hd, dim=-1)
                sl = card.x.shape[0]
                q = dit._rms_rope(q.reshape(1, sl, hds, hd), att.q_norm.weight, att.q_norm.eps, card.rope)[0]
                k = dit._rms_rope(k.reshape(1, sl, hds, hd), att.k_norm.weight, att.k_norm.eps, card.rope)[0]
                qkv = torch.stack((q, k, v.reshape(sl, hds, hd)))             # [3, S_r, heads, hd]
                # 2. trade, started at once: every card gets this card's tokens for its share of the heads
                for dst in cards:
                    a, b = heads_cut[dst.rank]
                    dst.inbox[card.rank] = link.send(qkv[:, :, a:b].contiguous(), dst.dev)
                del qkv, q, k, v, y
            _verified(i < verify, i, "norm, projections and rope", card)
        # 3. attention over the whole sequence for this card's heads
        for card in cards:
            r = card.rank
            with card.at():
                full = torch.cat(link.take(card.inbox), dim=1)                              # [3, S, heads_r, hd], tokens in card order
                qq, kk, vv = (full[j].transpose(0, 1).unsqueeze(0) for j in range(3))     # [1, heads_r, S, hd]
                blk = card.blocks[i]
                h0, h1 = heads_cut[r]
                if attend is None:
                    o = F.scaled_dot_product_attention(qq, kk, vv)
                else:
                    info = dict(base_info, heads=h1 - h0, head_offset=h0, all_heads=blk.attn.heads, head_dim=blk.attn.head_dim,
                                block_index=i, attn=blk.attn, x=None)
                    o = attend(qq, kk, vv, info)
                card.inbox = [None] * n
                del full, qq, kk, vv
                o = o[0].transpose(0, 1)                                  # [S, heads_r, hd]
                # 4. trade back, started at once: every card gets its own tokens for this card's heads
                for dst in cards:
                    a, b = bounds[dst.rank]
                    dst.outbox[r] = link.send(o[a:b].contiguous(), dst.dev)
                del o
            _verified(i < verify, i, "trade and attention", card)
        # 5. out projection, the residual, and the feed-forward on each card's own tokens
        for card in cards:
            r = card.rank
            with card.at():
                blk = card.blocks[i]
                sl = card.x.shape[0]
                o = torch.cat(link.take(card.outbox), dim=1).reshape(sl, blk.attn.heads * blk.attn.head_dim)      # heads in card order
                _sa, _ca, gate_a, shift_m, scale_m, gate_m = card.mods
                card.x = dit._mod_gate(card.x, gate_a, blk.attn.out_proj(o), card.segs)
                y = dit._mod_scale_shift(blk.norm2(card.x), shift_m, scale_m, card.segs)
                card.x = dit._mod_gate(card.x, gate_m, blk.mlp(y), card.segs)
                card.outbox = [None] * n
                card.mods = None
                if card.supply is not None:
                    card.supply.leave(i)
            _verified(i < verify, i, "output projection and feed-forward", card)
    return torch.cat([card.x.to(h.device) for card in cards])
