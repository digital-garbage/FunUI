"""Block influence on the server: record how far each block moves the picture rows, when this run was sent with recording on."""

import torch

MAX_ROWS = 512            # rows are strided down to about this many before the norms, so the cost does not grow with the sequence


class Tally:
    """One run's per-block sums, kept on the device until the run ends: no host sync per block per step."""

    def __init__(self, n):
        self.n = n
        self.sum = {k: [None] * n for k in ("raw", "ratio", "novelty")}
        self.count = {k: [0] * n for k in ("raw", "ratio", "novelty")}
        self.prev = (None, -1)                  # the previous block's push, for the novelty cosine

    def add(self, kind, block, value):
        s = self.sum[kind][block]
        self.sum[kind][block] = value if s is None else s + value
        self.count[kind][block] += 1

    def measure(self, block, x, inner, span):
        """Run the block and record how far it moved the picture rows."""
        sel = before = None
        if torch.is_tensor(x) and x.dim() == 2 and span is not None and span[1] <= x.shape[0] and span[1] > span[0]:
            sel = slice(span[0], span[1], max(1, (span[1] - span[0]) // MAX_ROWS))
            before = x[sel].detach().to(torch.float32, copy=True)       # read before the block runs: a block may write its residual into its input
        out = inner(x)
        if before is not None and torch.is_tensor(out) and out.shape[0] == x.shape[0]:
            delta = out[sel].detach().float() - before
            push = delta.norm()
            self.add("raw", block, push)
            self.add("ratio", block, push / before.norm().clamp(min=1e-8))
            last, last_block = self.prev
            if last is not None and block > last_block and last.shape == delta.shape:       # a block index that does not rise means a new step began
                self.add("novelty", block, torch.nn.functional.cosine_similarity(delta.flatten(), last.flatten(), dim=0))
            self.prev = (delta, block)
        return out

    def blocks_seen(self) -> int:
        return sum(1 for c in self.count["raw"] if c)

    def rows(self):
        """{name: [n_blocks] tensor} (NaN where a block saw nothing), or None when nothing was measured."""
        if not self.blocks_seen():
            return None
        rows = {}
        for name in ("ratio", "raw", "novelty"):
            have = [i for i, c in enumerate(self.count[name]) if c]
            vec = torch.full((self.n,), float("nan"))
            if have:
                vec[have] = torch.stack([self.sum[name][i].float() / self.count[name][i] for i in have]).cpu()
            rows[name] = vec
        return rows


def block_count(model) -> int:
    for part in ("denoiser", "transformer", "dit"):
        blocks = getattr(getattr(model, part, None), "blocks", None)
        if blocks is not None:
            return len(blocks)
    return 0


def video_rows(payload):
    layout = (payload or {}).get("layout") if isinstance(payload, dict) else None
    try:
        return next((int(a), int(b)) for a, b, kind in layout.segments if kind == "video")
    except (AttributeError, StopIteration, TypeError, ValueError):
        return None


def sample(run) -> None:
    if not run.learned.get("record"):
        return
    hooks, state = run.hooks, run.hooks.state
    n = block_count(run.model)
    if n == 0:
        run.note("this model type has no blocks to read, so nothing is measured")
        return
    tally = Tally(n)

    def block(inner, i, x):
        cache = run.values.get("history_cache")
        if state.probing or (cache is not None and cache.capturing):       # not a step of the clip: Streaming fills its cache
            return inner(x)
        return tally.measure(i, x, inner, video_rows(state.payload))

    def finished(i, x, denoised):
        if i + 1 < state.steps:
            return
        rows = tally.rows()
        if rows is None:
            run.note("recording is on but nothing was measured this run (no picture rows found in any block); this run teaches nothing")
            return
        for name, vec in rows.items():
            run.capture(name, vec)
        run.note(f"measured {tally.blocks_seen()} of {n} blocks; rate the clip to keep it")

    hooks.add("block", block)
    hooks.add("step_after", finished)
