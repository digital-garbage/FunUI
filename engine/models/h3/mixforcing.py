"""Mix Forcing streaming: the attention rules and the history cache that the Mix Forcing LoRA for H3 was trained with.

Mix Forcing (an autoregressive H3 LoRA trained with teacher forcing plus a bidirectional loss) makes a clip in chunks of 5 latent frames.
Its rules, followed here:
- the chunk's own prompt rows attend only to themselves, and the reference rows only to themselves;
- the chunk being made attends to its prompt, the references, every kept finished chunk and itself;
- a finished chunk is read once, clean, by a "commit" forward that sees its own prompt, the references and the chunks before it; its
  keys and values are kept for the chunks after it, at most 12 chunks;
- the chunks sit one after another on the timeline after the reference; once 12 are kept the window slides, and the kept keys are turned
  to their new places (rotary positions) instead of being read again;
- prompt rows and finished chunks run at the clean time, the reference picture just under it ("fixed t").
The steps of each chunk are the run's own sampler and step count (a turbo base runs few steps).
"""

import torch
import torch.nn.functional as F

from . import stream

MAX_CHUNKS = 12                  # the history window the LoRA was trained with
MARGIN = 12 << 30                # room kept free for the next chunk's steps and its decode beside the kept chunks


def place(i: int, keep: int, frames: int = stream.CHUNK_FRAMES) -> int:
    """The pixel frame chunk `i` starts at on its own window's timeline (`frames` a chunk)."""
    return frames * min(i, keep)


class MixCache:
    """Per block, the keys and values (rotary already applied) of each kept finished chunk's sound and picture rows, oldest first."""

    def __init__(self, keep: int = MAX_CHUNKS, rotate=None, frames: int = stream.CHUNK_FRAMES):
        self.keep = max(1, min(MAX_CHUNKS, int(keep)))
        self.frames = int(frames)         # pixel frames one chunk spans
        self.rotate = rotate             # (keys [1, H, rows, D], frames) -> keys turned `frames` later on the time axis
        self.blocks = {}                 # block index -> [(chunk index, k, v)]
        self.at = {}                     # chunk index -> the frame its keys are turned to now
        self.capturing = False
        self.pending = {}
        self.live = False
        self.dropped = 0                 # chunks let go early because the card was full

    def clear(self):
        self.blocks.clear()
        self.at.clear()
        self.pending.clear()
        self.capturing = self.live = False

    @property
    def chunks(self):
        return sorted(self.at)

    def ready_for(self, i: int) -> None:
        """Keep the last `keep` chunks before chunk `i` and turn each to where chunk `i`'s window puts it."""
        drop = [c for c in self.at if c < i - self.keep]
        for c in drop:
            del self.at[c]
        for b in self.blocks:
            self.blocks[b] = [e for e in self.blocks[b] if e[0] in self.at]
        start = place(i, self.keep, self.frames)
        for c in list(self.at):
            want = start - self.frames * (i - c)
            moved = want - self.at[c]
            if moved and self.rotate is not None:
                for b in self.blocks:
                    self.blocks[b] = [(cc, self.rotate(k, moved), v) if cc == c else (cc, k, v) for cc, k, v in self.blocks[b]]
            self.at[c] = want

    def stage(self, block, k, v):
        self.pending[block] = (k.detach().clone(), v.detach().clone())

    def commit(self, i: int, frame: int) -> None:
        """The staged keys and values become chunk `i`'s, placed at `frame`. When the card has no room left for them and for the next
        chunk's steps, the oldest kept chunks are let go first (one chunk at 768x768 is about 4 GB over H3's 50 blocks)."""
        if not self.pending:
            return
        for b, (k, v) in self.pending.items():
            self.blocks.setdefault(b, []).append((i, k, v))
        self.at[i] = frame
        self.pending = {}
        per_chunk = self.bytes() // max(1, len(self.at))
        while len(self.at) > 1 and self.room() is not None and self.room() < per_chunk + MARGIN:
            self.drop(min(self.at))
            self.dropped += 1

    def drop(self, c: int) -> None:
        self.at.pop(c, None)
        for b in self.blocks:
            self.blocks[b] = [e for e in self.blocks[b] if e[0] != c]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def room(self):
        """Bytes the card can still give (free, plus what PyTorch holds unused), or None off a CUDA card."""
        dev = next((e[1].device for e in (self.blocks.get(next(iter(self.blocks), None)) or [])), None) if self.blocks else None
        if dev is None or dev.type != "cuda":
            return None
        free, _total = torch.cuda.mem_get_info(dev)
        return free + torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)

    def history(self, block, like):
        got = self.blocks.get(block) if (self.live or self.capturing) else None
        if not got:
            return None
        k = torch.cat([e[1] for e in got], dim=2).to(device=like.device, dtype=like.dtype)
        v = torch.cat([e[2] for e in got], dim=2).to(device=like.device, dtype=like.dtype)
        return k, v

    def bytes(self):
        return sum(k.numel() * k.element_size() + v.numel() * v.element_size() for e in self.blocks.values() for _, k, v in e)


def time_rotation(denoiser):
    """(keys [1, H, rows, D], frames) -> the keys turned `frames` pixel frames later on the time axis: rotary rotations add, so a turn by
    the position (frames, 0, 0) moves the time part and leaves height and width alone."""
    from . import dit
    from .sampling import FRAME_RESCALE

    def turn(k, frames):
        pos = torch.tensor([[FRAME_RESCALE * float(frames), 0.0, 0.0]], dtype=torch.float64)
        c, s = dit.rope_rotation(denoiser.rope_freqs(pos, k.device), torch.float32)
        c, s = c.reshape(1, 1, 1, -1), s.reshape(1, 1, 1, -1)
        half = c.shape[-1]
        x = k.float()
        x1, x2 = x[..., :half], x[..., half:2 * half]
        out = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s, x[..., 2 * half:]], dim=-1)
        return out.to(k.dtype)
    return turn


def _spans(layout):
    text = [(a, b) for a, b, kind in layout.segments if kind == "text"]
    refs = [(a, b) for a, b, kind in layout.segments if kind in ("ref_img", "ref_audio")]
    target = [(a, b) for a, b, kind in layout.segments if kind in ("audio", "video")]
    other = [(a, b, kind) for a, b, kind in layout.segments if kind not in ("text", "ref_img", "ref_audio", "audio", "video")]
    return text, refs, target, other


def _rows(spans, device):
    parts = [torch.arange(a, b, device=device) for a, b in spans]
    return torch.cat(parts) if parts else torch.zeros(0, dtype=torch.long, device=device)


def attention(cache: MixCache):
    """The attention hook of a Mix Forcing run (see the module text). Rows of any other kind (pinned frames) are treated as target rows."""
    def attend(call, q, k, v, info=None):
        info = info or {}
        layout = info.get("layout")
        if layout is None:
            return call(q, k, v, info)
        text, refs, target, other = _spans(layout)
        dev = q.device
        out = torch.empty_like(q)
        bias = info.get("key_bias")                                 # weighted words: the bias of the rows a part reads
        for group in (text, refs):
            if group:
                r = _rows(group, dev)
                out[:, :, r] = F.scaled_dot_product_attention(q[:, :, r], k[:, :, r], v[:, :, r],
                                                              attn_mask=None if bias is None else bias[..., r])
        tgt = _rows(target + [(a, b) for a, b, _ in other], dev)
        if not tgt.numel():
            return out
        seen = [k[:, :, _rows(text + refs, dev)]], [v[:, :, _rows(text + refs, dev)]]
        hist = cache.history(info.get("block_index"), k)            # a finished chunk being read sees the chunks before it, as a new one does
        if hist is not None:
            seen[0].append(hist[0])
            seen[1].append(hist[1])
        if cache.capturing and info.get("block_index") is not None:
            cache.stage(info["block_index"], k[:, :, _rows(target, dev)], v[:, :, _rows(target, dev)])
        seen[0].append(k[:, :, tgt])
        seen[1].append(v[:, :, tgt])
        # plain attention here: the sparse kernels read row ranges from the layout and expect the queries and keys to be those rows
        keys = torch.cat(seen[0], dim=2)
        if bias is not None:
            read = _rows(text + refs, dev)
            stored = 0 if hist is None else hist[0].shape[2]
            bias = torch.cat([F.pad(bias[..., read], (0, stored)), bias[..., tgt]], dim=-1)
        out[:, :, tgt] = F.scaled_dot_product_attention(q[:, :, tgt], keys, torch.cat(seen[1], dim=2), attn_mask=bias)
        return out
    return attend
