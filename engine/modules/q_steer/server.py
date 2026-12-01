"""Taste attention on the attention hook: the picture rows' queries are read and pushed before the position rotation."""

import torch

from backend.sampling.prompt_taste import unpack
from shared import blocks as B


def rotate(rows, c, s, inverse=False):
    """Split-half position rotation of rows [H, n, D] by (cos, sin) [n, half] (the model's own), or its inverse."""
    half = c.shape[-1]
    c, s = c.to(rows.dtype)[None], (-s if inverse else s).to(rows.dtype)[None]
    x1, x2 = rows[..., :half], rows[..., half:2 * half]
    return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s, rows[..., 2 * half:]), dim=-1)


def sample(run) -> None:
    got = run.learned
    if not got or "dirs" not in got:
        raise ValueError("Taste attention: the request carries no directions (they are worked out on your computer when the run is "
                         "sent; this request came from elsewhere).")
    strength = float(run.settings.get("strength", 0.0))
    n = B.block_count(run.model)
    steer = [b for b in got.get("steer") or [] if b < n]
    dirs = {int(b): unpack(e) for b, e in got["dirs"].items() if int(b) < n}
    state = run.hooks.state
    dit = run.model.denoiser
    live = {"layout": None, "rope": None, "pushed": 0}

    def angles(layout, dtype):
        if live["layout"] is not layout:
            ang = dit.rope_freqs(layout.position_ids, next(dit.parameters()).device)
            ang = ang[:, :ang.shape[-1] // 2]
            live["layout"], live["rope"] = layout, (torch.cos(ang), torch.sin(ang))
        return live["rope"]

    def attention(call, q, k, v, info):
        layout = info.get("layout")
        block = info.get("block_index")
        span = B.video_rows(state.payload)
        if span is None or state.probing or layout is None or q.dim() != 4 or q.shape[0] != 1 or q.shape[2] <= span[0]:
            return call(q, k, v, info)
        lo, hi = span
        rows = q[0, :, lo:hi]                                        # [H, n, D], already rotated
        c, s = angles(layout, q.dtype)
        c, s = c[lo:hi], s[lo:hi]
        heads, count, dim = rows.shape
        if state.step >= state.steps - 1:
            natural = rotate(rows.float(), c, s, inverse=True)
            run.capture(str(block), natural.transpose(0, 1).reshape(count, -1).mean(0).detach())
        direction = dirs.get(block)
        if direction is None or strength <= 0.0:
            return call(q, k, v, info)
        if direction.numel() != heads * dim:
            return call(q, k, v, info)                               # taught on another model: learning only there
        norm = torch.linalg.vector_norm(rows, dim=-1, dtype=torch.float32).mean()
        push = B.mapped(state, "attention", block, strength, steer)
        scale = torch.where(torch.isfinite(norm) & (norm > 0), norm * push, torch.zeros_like(norm))
        d = direction.to(device=q.device, dtype=q.dtype).view(heads, 1, dim) * scale.to(q.dtype)
        q = q.clone()
        q[0, :, lo:hi] += rotate(d.expand(heads, count, dim), c, s)
        live["pushed"] += 1
        return call(q, k, v, info)

    run.hooks.add("attention", attention)

    def report(i, x, denoised):
        if i + 1 < state.steps:
            return
        if strength > 0 and dirs and not live["pushed"]:
            run.note("changed nothing: no push reached a picture row (or the learned directions are from another model)")
        elif live["pushed"]:
            run.note(f"pushed {sorted(dirs)} at {strength:g} ({live['pushed']} attention call(s))")

    run.hooks.add("step_after", report)
