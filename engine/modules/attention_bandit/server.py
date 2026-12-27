"""The explorer on the server: applies the changes the client drew for this run, on the attention hook."""

import math

import torch

RANK = 4                                    # each layout push is a low-rank change of the attention input
BANDS = 4
_PUSHES = {}


def layout_push(x, mode, size):
    """`x` plus a low-rank change that is always the same for this mode: a share `size` of its own length.
    The change is `(x A) B` with fixed random A, B (the same for a mode in every block), so a mode is a direction
    to try again, not a draw per seed."""
    if not mode or not size:
        return x
    d = x.shape[-1]
    key = (mode, d, x.device, x.dtype)
    if key not in _PUSHES:
        gen = torch.Generator().manual_seed(7919 * mode + d)
        a = torch.randn(d, RANK, generator=gen) / math.sqrt(d)
        b = torch.randn(RANK, d, generator=gen)
        _PUSHES[key] = (a.to(x.device, x.dtype), b.to(x.device, x.dtype))
    a, b = _PUSHES[key]
    delta = (x @ a) @ b
    delta.mul_((size * torch.linalg.vector_norm(x) / torch.linalg.vector_norm(delta).clamp_min(1e-6)).to(x.dtype))
    return delta.add_(x)


def segments(layout):
    """{kind: (start, stop)} of the packed sequence, or {} when the model does not say."""
    try:
        return {kind: (int(a), int(b)) for a, b, kind in layout.segments}
    except (AttributeError, TypeError, ValueError):
        return {}


def region_spans(seg):
    """[(start, stop)] per region: the target picture in equal time bands (its rows run frame by frame), then the
    target sound. [] when the layout is unknown."""
    if "video" not in seg or "audio" not in seg:
        return []
    a, b = seg["video"]
    edges = [a + (b - a) * i // BANDS for i in range(BANDS + 1)]
    return [(edges[i], edges[i + 1]) for i in range(BANDS)] + [seg["audio"]]


def sample(run) -> None:
    got = run.learned
    if not got or "factors" not in got:
        raise ValueError("Attention explorer: the request carries no draw (it is made on your computer when the run "
                         "is sent; this request came from elsewhere).")
    factors = {int(b): (float(t), float(p)) for b, (t, p) in got["factors"].items()}
    regions = [float(f) for f in got.get("regions") or [1.0] * (BANDS + 1)]
    region_wanted = any(f != 1.0 for f in regions)
    sound = bool(got.get("sound", True))
    layout = got.get("layout") or None
    lay_blocks = set(layout["blocks"]) if layout else set()
    lay_steps = set(layout["steps"]) if layout else set()
    hooks, rs = run.hooks, run.hooks.state
    live = {"calls": 0, "scaled": 0, "text": 0, "regions": 0, "spared": 0, "unsure": 0, "layout": 0, "blocks": set()}
    text_wanted = any(p != 1.0 for _t, p in factors.values())

    def attention(call, q, k, v, info):
        live["calls"] += 1
        block = info.get("block_index")
        live["blocks"].add(block)
        if layout and block in lay_blocks and rs.step in lay_steps:
            q, k, v = (layout_push(t, layout["mode"], layout["size"]) for t in (q, k, v))
            live["layout"] += 1
        f = factors.get(block)
        if f is None or (f == (1.0, 1.0) and not region_wanted):
            return call(q, k, v, info)
        temperature, prompt = f
        live["scaled"] += 1
        seg = segments(info.get("layout"))
        if temperature != 1.0:
            out = q / temperature
            audio = seg.get("audio")
            if not sound:
                if audio is not None and audio[1] <= q.shape[2]:
                    out[:, :, audio[0]:audio[1]] = q[:, :, audio[0]:audio[1]]
                    live["spared"] += 1
                else:
                    live["unsure"] += 1
            q = out
        if region_wanted:
            spans = region_spans(seg)
            if spans and spans[-1][1] <= q.shape[2]:
                q = q.clone()
                for (a, b), factor in zip(spans, regions):
                    if factor != 1.0:
                        q[:, :, a:b] /= factor         # only those rows ask differently
                live["regions"] += 1
        if prompt != 1.0:
            a, b = seg.get("text", (0, 0))
            n = b - a if a == 0 else 0
            if 0 < n < k.shape[2]:
                k = k.clone()
                k[:, :, :n] *= prompt                  # the prompt's keys only
                live["text"] += 1
        return call(q, k, v, info)

    hooks.add("attention", attention)
    prompt = run.values.get("prompt") if run.values.get("plain_prompt") is None else run.values["plain_prompt"]
    if prompt is not None:
        pooled = prompt.detach().float()
        while pooled.dim() > 1:
            pooled = pooled.mean(dim=0)
        run.capture("cond", pooled.half())

    def report(i, x, d):
        if i + 1 < rs.steps:
            return
        seen = [b for b in live["blocks"] if b is not None]
        far = sorted(b for b in factors if seen and b > max(seen))
        if far:
            run.note(f"blocks {far[0]} and up are past this model's last block, so they change nothing")
        if not live["scaled"] and any(f != (1.0, 1.0) for f in factors.values()):
            run.note(f"changed nothing this run: no attention call reached the changed blocks ({live['calls']} calls seen)")
        elif text_wanted and not live["text"]:
            run.note("prompt focus changed nothing: this model does not say where the prompt sits in its sequence")
        elif region_wanted and not live["regions"]:
            run.note("clip regions changed nothing: this model does not say where the picture and sound sit")
        elif not sound and live["unsure"]:
            run.note(f"the sound could not be told apart from the picture in {live['unsure']} attention calls, so those changed both")
        else:
            run.note(f"applied to {live['scaled']} of {live['calls']} attention calls"
                     + (f", prompt keys in {live['text']}" if text_wanted else "")
                     + (f", clip regions in {live['regions']}" if region_wanted else "")
                     + (f", layout push in {live['layout']}" if layout else ""))
        if layout and not live["layout"]:
            run.note("the layout push changed nothing: no attention call reached its blocks on those steps")

    hooks.add("step_after", report)
