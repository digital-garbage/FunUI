"""REINS on the blocks' output: the picture rows are recorded at every block on the last step and pushed along the learned direction at the named ones."""

import torch

from backend.sampling.prompt_taste import unpack
from shared import blocks as B


def sample(run) -> None:
    got = run.learned
    if not got or "dirs" not in got:
        raise ValueError("REINS: the request carries no directions (they are worked out on your computer when the run is sent; "
                         "this request came from elsewhere).")
    strength = float(run.settings.get("strength", 0.0))
    n = B.block_count(run.model)
    steer = [b for b in got.get("steer") or [] if b < n]
    dirs = {int(b): unpack(e) for b, e in got["dirs"].items() if int(b) < n}
    state = run.hooks.state
    cast, live = {}, {"pushed": 0, "seen": set()}

    if strength <= 0:
        run.note("enabled: learning only (strength is zero)")
    elif not dirs:
        run.note("enabled: learning only; no steering direction is available for the selected blocks yet")
    else:
        run.note(f"enabled: ready to steer {len(dirs)} block(s) at strength {strength:g}")

    def hook(inner, i, x):
        out = inner(x)
        span = B.video_rows(state.payload)
        if span is None or state.probing:
            return out
        rows = out[span[0]:span[1]]
        if state.step >= state.steps - 1:
            run.capture(str(i), rows.mean(0, dtype=torch.float32).detach())       # before the push: what is learned is the model's own behaviour
        direction = dirs.get(i)
        if direction is None or strength <= 0.0:
            return out
        if direction.numel() != rows.shape[-1]:
            return out                                               # taught on another model: learning only there
        d = cast.get((i, rows.dtype))
        if d is None:
            d = cast[(i, rows.dtype)] = direction.to(device=rows.device, dtype=rows.dtype)
        norm = torch.linalg.vector_norm(rows, dim=-1, dtype=torch.float32).mean()
        push = B.mapped(state, "residual", i, strength, steer)       # the Block map (when this model has a profile) nudges the strength per block
        scale = torch.where(torch.isfinite(norm) & (norm > 0), norm * push, torch.zeros_like(norm))     # no host sync: a bad norm makes the push zero
        rows += d * scale.to(rows.dtype)
        live["pushed"] += 1
        return out

    run.hooks.add("block", hook)

    def report(i, x, denoised):
        if i + 1 < state.steps:
            return
        if strength > 0 and dirs and not live["pushed"]:
            run.note("changed nothing: no push reached a picture row (or the learned directions are from another model)")
        elif live["pushed"]:
            run.note(f"pushed {sorted(dirs)} at {strength:g} ({live['pushed']} block call(s))")

    run.hooks.add("step_after", report)
