"""DynaShift on the schedule hook."""

import torch

FULL_UNTIL = 8        # at or below this many steps the shift is applied in full


def shifted(sigmas, start, end, adapt=True):
    """`sigmas` (1-D, descending, 1 -> 0) with every interior value bent by a shift running from `start` to `end`.
    First and last values are kept."""
    n = len(sigmas) - 1
    if n < 2:
        return sigmas
    s = sigmas.detach().double().clone()
    weight = min(1.0, FULL_UNTIL / n) if adapt else 1.0
    prev = s[0]
    for i in range(1, n):
        k = 1.0 + (start + (end - start) * i / n - 1.0) * weight
        v = k * s[i] / (1.0 + (k - 1.0) * s[i])
        v = torch.minimum(v, prev - 1e-4)                  # stay strictly descending
        v = torch.maximum(v, s[n] + 1e-4)
        s[i] = prev = v
    return s.to(device=sigmas.device, dtype=sigmas.dtype)


def sample(run) -> None:
    s = run.settings
    start, end, adapt = float(s.get("start", 1.5)), float(s.get("end", 1.0)), bool(s.get("adapt", True))

    def schedule(sigmas):
        out = shifted(sigmas, start, end, adapt)
        run.note(f"{len(sigmas) - 1} step(s), noise levels " + ", ".join(f"{float(a):.3f}" for a in out.flatten()[:12].tolist()))
        return out

    run.hooks.add("schedule", schedule)
    run.note(f"shift {start:g} -> {end:g}" + (", fading out above 8 steps" if adapt else ""))
