"""Camera move on the model call: the picture is warped per frame going in and carried back coming out."""

import math
from dataclasses import dataclass

import torch


def finite(v, default, lo, hi):
    v = float(v)
    return default if v != v else min(max(v, lo), hi)


@dataclass(frozen=True)
class Move:
    pan_x: float = 0.0
    pan_y: float = 0.0
    zoom: float = 1.0
    focus_x: float = 0.5
    focus_y: float = 0.5
    step: int = 3

    def still(self):
        return self.pan_x == 0.0 and self.pan_y == 0.0 and abs(math.log(self.zoom)) < 1e-6

    def first_step(self, steps):
        return min(max(int(self.step) - 1, 0), max(int(steps) - 1, 0))

    def describe(self):
        bits = []
        for v, neg, pos in ((self.pan_x, "left", "right"), (self.pan_y, "up", "down")):
            if v:
                bits.append(f"pan {pos if v > 0 else neg} {abs(v):.2f}")
        if abs(math.log(self.zoom)) >= 1e-6:
            bits.append(f"zoom {'in' if self.zoom > 1 else 'out'} x{self.zoom:.2f} toward ({self.focus_x:.2f}, {self.focus_y:.2f})")
        return ", ".join(bits)


def _axis(t_count, size, pan, zoom, focus):
    """Source cell of every output cell on one axis -> [T, size] (may leave [0, size))."""
    u = torch.linspace(0.0, 1.0, t_count) if t_count > 1 else torch.zeros(1)
    scale = zoom ** u
    f = focus * size
    p = torch.arange(size, dtype=torch.float32) + 0.5
    q = f + (p[None, :] - f) / scale[:, None] + (u * pan * size)[:, None]
    return torch.floor(q).long()


def sources(move, t_count, h, w):
    return (_axis(t_count, h, move.pan_y, move.zoom, move.focus_y),
            _axis(t_count, w, move.pan_x, move.zoom, move.focus_x))


def warp(video, move, sigma, generator):
    """[C, T, h, w] seen through the move. Uncovered cells get fresh noise at level `sigma`."""
    c, t, h, w = video.shape
    iy, ix = (v.to(video.device) for v in sources(move, t, h, w))
    ok_y, ok_x = (iy >= 0) & (iy < h), (ix >= 0) & (ix < w)
    fresh = torch.randn(video.shape, generator=generator).to(video) * float(sigma)
    out = torch.empty_like(video)
    for f in range(t):
        moved = video[:, f][:, iy[f].clamp(0, h - 1)[:, None], ix[f].clamp(0, w - 1)[None, :]]
        keep = (ok_y[f][:, None] & ok_x[f][None, :])[None]
        out[:, f] = torch.where(keep, moved, fresh[:, f])
    return out


def unwarp(moved, original, move):
    """Carry `moved` back into the original frame; cells the move never showed keep `original`."""
    c, t, h, w = moved.shape
    iy, ix = (v.to(moved.device) for v in sources(move, t, h, w))
    ok_y, ok_x = (iy >= 0) & (iy < h), (ix >= 0) & (ix < w)
    out = original.clone()
    for f in range(t):
        ys, xs = iy[f][ok_y[f]], ix[f][ok_x[f]]
        out[:, f][:, ys[:, None], xs[None, :]] = moved[:, f][:, ok_y[f]][:, :, ok_x[f]]
    return out


def sample(run) -> None:
    s = run.settings
    move = Move(pan_x=finite(s.get("pan_x", 0.0), 0.0, -1.0, 1.0), pan_y=finite(s.get("pan_y", 0.0), 0.0, -1.0, 1.0),
                zoom=finite(s.get("zoom", 1.0), 1.0, 0.5, 2.0), focus_x=finite(s.get("focus_x", 0.5), 0.5, 0.0, 1.0),
                focus_y=finite(s.get("focus_y", 0.5), 0.5, 0.0, 1.0), step=int(s.get("step", 3)))
    if move.still():
        run.note("inactive: no pan and no zoom is set, so there is nothing to move")
        return
    state = run.hooks.state
    live = {"seen": set(), "moved": 0, "multi": False, "step": -1, "checked": False, "off": False, "seed": 0}

    def check():
        """Read at the first model call: the run's own inputs (the seed, any start picture) are known only once sampling has begun."""
        live["checked"] = True
        payload = state.payload if isinstance(state.payload, dict) else {}
        starts = len(payload.get("cond_video_latents") or []) - len([r for r in (payload.get("refs") or []) if "latent" in r])    # reference pictures are not a start picture
        if starts > 0 or payload.get("keyframes"):
            live["off"] = True
            run.note("inactive: the start picture is not empty (a start video or keyframes), so the picture is not moved")
        live["seed"] = int(payload.get("seed") or 0)

    def model_call(call, x, sigma, *rest):
        if not live["checked"]:
            check()
        if state.probing or live["multi"] or live["off"]:
            return call(x, sigma, *rest)
        if state.step <= live["step"] and state.step == 0:
            live["seen"] = set()                              # a new pass over the schedule
        live["step"] = i = state.step
        if i in live["seen"]:
            live["multi"] = True
            run.note("inactive from here: the model is called more than once per step (a second-order sampler); use euler-style sampling")
            return call(x, sigma, *rest)
        live["seen"].add(i)
        if i < move.first_step(state.steps):
            return call(x, sigma, *rest)
        video, rebuild_x = state.video_of(x)
        if video.shape[0] != 1:
            run.note("inactive: batched calls (CFG above 1) are not supported, so the picture is not moved")
            return call(x, sigma, *rest)
        if video.shape[2] < 2:
            run.note("inactive: one latent frame has nothing to move across")
            return call(x, sigma, *rest)
        gen = torch.Generator().manual_seed((live["seed"] ^ 0x5CA3E12A) + int(i))
        vid = video[0]
        now = float(sigma.max()) if hasattr(sigma, "max") else float(sigma)
        moved = rebuild_x(warp(vid, move, now, gen)[None])
        d = call(moved, sigma, *rest)
        live["moved"] += 1
        if i >= state.steps - 1:
            return d                                          # the model's own answer, left moved
        dv, rebuild_d = state.video_of(d)
        return rebuild_d(unwarp(dv[0], vid, move)[None].to(dv.dtype))

    run.hooks.add("model_call", model_call)
    run.note(f"{move.describe()}, from step {move.step}")
