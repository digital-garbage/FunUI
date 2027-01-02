"""Relax Forcing memory for Streaming: instead of whole past chunks, a new chunk sees three short things from the clip so far.

- the first two latent frames of the clip (the look it started with);
- one latent frame from the middle of the clip: like the first ones and unlike the latest one;
- the latest frames (the motion overlap, or the last latent frame without it).
The first two and the middle one are laid on the timeline right before the latest, however far back they were made.

Paper: Relax Forcing, Zhao et al., arXiv 2603.21366. Code (Apache-2.0): https://github.com/zengqunzhao/Relax-Forcing. Frames are
compared as there, by the attention keys of the first block averaged over each frame. Ported as a method: the model here reads the
frames as condition rows, not from a key-value cache.
"""
import torch
import torch.nn.functional as F

SINK = 2              # latent frames of the clip's start
CANDIDATES = 4        # middle frames compared
REPEAT = 2.0          # how much likeness to the latest frame counts against a middle frame
ROWS = 2048           # video rows read at a time for the keys


def offset(k):
    """The pixel frame latent frame `k` of a chunk starts at (each block of 5 latent frames is 17: 1, then 4 each)."""
    return 17 * (k // 5) + (0 if k % 5 == 0 else 1 + 4 * (k % 5 - 1))


def span(k):
    """Pixel frames latent frame `k` of a chunk covers."""
    return 1 if k % 5 == 0 else 4


class Memory:
    def __init__(self):
        self.clear()

    def clear(self):
        self.frames = []          # every finished latent frame in order, [1, C, 1, h, w] on the CPU
        self.where = []           # its place inside its chunk
        self.keys = []            # its key prototype, or None when none was read
        self.seen = None          # prototypes of the chunk being made
        self.compared = self.guessed = 0      # middle frames picked by their keys, and without them

    def add(self, video):
        """`video`: a finished chunk's latent, without the frames it was only shown."""
        seen, self.seen = self.seen, None
        n = video.shape[2]
        for k in range(n):
            self.frames.append(video[:, :, k:k + 1].detach().to("cpu", copy=True))
            self.where.append(k)
            self.keys.append(seen[k - n] if seen is not None and seen.shape[0] >= n else None)

    def pick(self, tail):
        """(the start frames, the middle frame or None) as indices, for a chunk that already sees the last `tail` latent frames."""
        end = len(self.frames) - tail
        sink = list(range(min(SINK, max(0, end))))
        middle = end - len(sink)
        if middle <= 0:
            return sink, None
        first = len(sink) + middle // 2
        count = min(CANDIDATES, end - first)
        if count <= 1:
            return sink, first
        found = torch.linspace(first, end - 1, count + 1).long().unique()[:-1].tolist()
        anchor = [self.keys[i] for i in sink]
        last = self.keys[-1]
        if last is None or any(k is None for k in anchor + [self.keys[i] for i in found]):
            self.guessed += 1
            return sink, found[len(found) // 2]
        self.compared += 1
        anchor = F.normalize(torch.stack(anchor).mean(0), dim=-1)
        last = F.normalize(last, dim=-1)
        scores = [float(F.normalize(self.keys[i], dim=-1) @ (anchor - REPEAT * last)) for i in found]
        return sink, found[scores.index(max(scores))]

    def blocks(self, tail, start):
        """Condition blocks for the next chunk. `tail`: latent frames the chunk already sees at the end of the clip; `start`: the pixel
        frame, on the chunk's own timeline, where those begin."""
        sink, middle = self.pick(tail)
        out = []
        at = start
        if middle is not None:
            k = self.where[middle]
            at -= span(k)
            out.append({"index": at, "latent": self.frames[middle], **({"phase": k % 5} if k % 5 else {})})
        if sink:
            at -= sum(span(self.where[i]) for i in sink)
            out.insert(0, {"index": at, "latent": torch.cat([self.frames[i] for i in sink], dim=2)})
        return out


def attention(memory, state):
    """An attention hook that only reads: at a chunk's last step, the first block's keys averaged over each latent frame."""
    def hook(call, q, k, v, info=None):
        info = info or {}
        layout, module, x = info.get("layout"), info.get("attn"), info.get("x")
        if (info.get("block_index") == 0 and layout is not None and module is not None and x is not None
                and state.step >= state.steps - 1 and not (state.reading or state.probing or state.negative or state.suggesting)):
            memory.seen = prototypes(module, x, layout)
        return call(q, k, v, info)
    return hook


def prototypes(module, x, layout):
    """[latent frames, head_dim]: the block's own keys (before rotary positions), averaged over each frame's rows and the heads."""
    frames = layout.signature[1]
    a, b = next((a, b) for a, b, kind in layout.segments if kind == "video")
    per = (b - a) // frames
    size = module.heads * module.head_dim
    out = []
    with torch.no_grad():
        for f in range(frames):
            total = 0
            for at in range(a + f * per, a + (f + 1) * per, ROWS):
                rows = x[at:min(at + ROWS, a + (f + 1) * per)]
                keys = module.qkv_proj(rows)[:, size:2 * size].reshape(-1, module.heads, module.head_dim)
                keys = F.rms_norm(keys.float(), (module.head_dim,), None if module.k_norm.weight is None else module.k_norm.weight.float(),
                                  module.k_norm.eps)
                total = total + keys.sum(dim=(0, 1))
            out.append(total / (per * module.heads))
    return torch.stack(out).cpu()
