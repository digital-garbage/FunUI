"""STAS on one block's output: the massive channels of the picture rows are set to alpha x their peak on the first steps."""

import math

import torch

from shared import blocks as B

EARLY_FRACTION = 0.4        # first 20 of 50 steps
EDGE = 0.08                 # p: head and tail share of each frame's tokens
MA_RATIO = 50.0
MAX_DIMS = 8


def first_steps(total):
    """How many of `total` steps are steered."""
    return max(1, math.ceil(EARLY_FRACTION * int(total)))


def target_rows(frames, per_frame, edge=EDGE):
    """Row indices (within the video rows) of S: all of frame 0, then the head and tail `edge` share of every frame.
    Rows are frame-major, as H3 packs them."""
    k = max(1, round(edge * per_frame))
    within = torch.cat([torch.arange(k), torch.arange(per_frame - k, per_frame)]).unique()
    rows = (torch.arange(frames)[:, None] * per_frame + within[None, :]).flatten()
    return torch.cat([torch.arange(per_frame), rows]).unique()


def ma_dims(video):
    """-> (channel indices, their peaks, their peak/mean ratios, the strongest ratio of any channel). `video` is [n, D]."""
    peak = torch.maximum(video.amax(dim=0).float().abs(), video.amin(dim=0).float().abs())
    mean = video[::max(1, video.shape[0] // 1024)].float().abs().mean().clamp(min=1e-12)
    ratio = peak / mean
    dims = torch.nonzero(ratio > MA_RATIO).flatten()
    if not dims.numel():
        return dims, peak[dims], ratio[dims], float(ratio.max())
    if dims.numel() > MAX_DIMS:
        dims = dims[ratio[dims].topk(MAX_DIMS).indices]
    return dims, peak[dims], ratio[dims], float(ratio.max())


def steer(video, rows, dims, peaks, alpha):
    """Set video[rows, dims] to alpha * peak * sign, in place."""
    if not dims.numel() or not rows.numel():
        return video
    r, d = rows.to(video.device)[:, None], dims.to(video.device)[None, :]
    target = (alpha * peaks.to(video.device))[None, :] * torch.sign(video[r, d].float())
    video[r, d] = target.to(video.dtype)
    return video


def picture_span(payload):
    """(first row, rows, rows per latent frame) of the target picture, or None when the model does not say."""
    layout = (payload or {}).get("layout") if isinstance(payload, dict) else None
    try:
        a, b, _ = next(seg for seg in layout.segments if seg[2] == "video")
        frames = int(layout.signature[1])
    except (AttributeError, StopIteration, TypeError, ValueError, IndexError):
        return None
    count = int(b) - int(a)
    return (int(a), count, count // frames) if frames > 0 and count % frames == 0 else None


def sample(run) -> None:
    got = run.learned
    if not got or "alpha" not in got:
        raise ValueError("STAS: the request carries no strength (it is drawn on your computer when the run is sent; "
                         "this request came from elsewhere).")
    alpha, block, learn = float(got["alpha"]), int(got["block"]), bool(got.get("learn"))
    n = B.block_count(run.model)
    if not 0 <= block < n:
        raise ValueError(f"STAS: block {block} is not a block of this model (0-{n - 1}).")
    state = run.hooks.state
    live = {"steered": 0, "empty": 0, "dims": None, "why": None, "best": 0.0, "rows": {}}

    def hook(inner, i, x):
        out = inner(x)
        if state.step >= first_steps(state.steps):
            return out
        span = picture_span(state.payload)
        if span is None:
            live["why"] = "picture rows not found as whole frames in this sequence, nothing steered"
            return out
        a, count, per_frame = span
        rows = live["rows"].get(span)
        if rows is None:
            rows = live["rows"][span] = target_rows(count // per_frame, per_frame)
        picture = out[a:a + count]                         # a view: steered in place
        dims, peaks, ratios, strongest = ma_dims(picture)
        live["best"] = max(live["best"], strongest)
        if not dims.numel():
            live["empty"] += 1
            return out
        steer(picture, rows, dims, peaks, alpha)
        live["steered"] += 0 if state.probing else 1
        if live["dims"] is None:
            live["dims"] = ", ".join(f"{int(d)} ({float(r):.0f}x)" for d, r in zip(dims, ratios))
        return out

    run.hooks.add("block", hook, block=block)

    def report(i, x, denoised):
        if i + 1 < state.steps:
            return
        if live["steered"]:
            run.note(f"alpha {alpha:.2f} at block {block}: steered {live['steered']} call(s), channels {live['dims']}"
                     + (f"; {live['empty']} call(s) had no massive channel" if live["empty"] else ""))
            if learn:
                run.capture("v", torch.tensor(alpha))
                run.capture("b", torch.tensor(block))       # an alpha means something per block
        else:
            run.note("inactive: " + (live["why"] or f"no channel at block {block} is over {MA_RATIO:.0f}x the mean "
                                                    f"(the strongest was {live['best']:.0f}x), nothing steered; try another block"))

    run.hooks.add("step_after", report)
