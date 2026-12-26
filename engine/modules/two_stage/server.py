"""At the sample station: the module hands the model a Stages object, and the model runs the two stages with it."""

from pathlib import Path

from . import resize as R


class Stages:
    """What a model that runs in stages asks: `plan(sigmas, h, w, sampling)` and `enlarge(video, h, w)`."""

    def __init__(self, settings, note, upscaler=None, use=None, steppe=None):
        s = settings
        self.steppe = steppe                  # a Steppe upscaler (and its memory context) that finishes the run instead of more sampling, or None
        self.steppe_size, self.steppe_frames = bool(s.get("steppe_size", True)), bool(s.get("steppe_frames", False))
        self.size, self.steps = float(s.get("size", 0.7)), int(s.get("steps", 2))
        self.refine, self.finish = int(s.get("refine_steps", 3)), bool(s.get("finish_first", False))
        self.back_up, self.start = float(s.get("back_up", 0.5)), float(s.get("start_sigma", 0.0))
        self.method = s.get("resize", "spectral") if s.get("resize", "spectral") in R.METHODS + ("spectral",) else "bicubic"
        self.sampler2, self.scheduler2 = s.get("sampler2") or "", s.get("scheduler2") or ""
        self.note, self.upscaler, self.use = note, upscaler, use
        self.values = {}                      # the run's shared values: Few-step marks itself there, and the first and second stage then share its steps
        self.shrink_refs = bool(s.get("shrink_references", True)) or steppe is not None      # the whole Steppe run is small: its pictures are too
        self.c2s = s.get("finish_by") == "c2s"           # Coarse-to-Sparse: a grid for every step from the model's spectrum, and a shrinking attention window
        self.delta = float(s.get("c2s_delta", 0.05))
        self.lowest = float(s.get("c2s_size", 0.6))
        self.learned = s.get("c2s_spectrum", "paper") == "learned"
        self.frames = bool(s.get("c2s_frames", False))
        self.lowest_frames = float(s.get("c2s_frames_size", 0.5))
        self.windowed = bool(s.get("c2s_window", False))
        self.eta = float(s.get("c2s_eta", 0.1))
        self.spec = None
        self.spectral = self.c2s or self.method == "spectral"       # the hand-over: SPEED's spectral noise expansion of the noisy state

    def small_ratio(self, h, w) -> float:
        """How much smaller (per side) the first stage's picture is than the full one: 1.0 when the run is not staged."""
        if self.c2s:
            return self.lowest
        if self.steppe is not None:
            return min(1.0, self._half(h)[0] / h) if self.steppe_size else 1.0
        grid = R.small_grid(h, w, self.size)
        return 1.0 if grid == (h, w) else grid[0] / h

    @staticmethod
    def _half(*sides) -> tuple:
        """The latent sides Steppe doubles back to (or just past) these, kept even for H3's 2x2 patches."""
        return tuple(-(-n // 2) + (-(-n // 2)) % 2 for n in sides)

    def plan(self, sigmas, h, w, sampling=None, frames=None):
        """-> {first, second, cut, grid} or a sentence saying why the run is not staged. Coarse-to-Sparse: {c2s, grids (latent t, h, w
        per step), sigmas, grid (the first step's h, w)}."""
        if self.steppe is not None:
            return self._steppe_plan(sigmas, h, w)
        if self.c2s:
            return self._c2s_plan(sigmas, h, w, frames)
        from backend.sampling import schedules

        follows = "Few-step" if self.values.get("few_step") else self.values.get("own_steps")       # who brought steps of its own
        balanced = not follows and sampling is not None and self.values.get("base_schedule") == "h3_balanced"
        refine_grid = not follows and sampling is not None and self.values.get("base_schedule") == "h3_refine"
        def grid_for(n):
            if balanced:
                return schedules.h3_balanced(sampling, n)
            if refine_grid:
                return schedules.h3_refine(sampling, n)
            return R.whole_range(sigmas, n)

        if follows:
            # An adapter brought its own few steps: they are split between the stages in the ratio set here, not stretched to this module's own counts.
            total = len(sigmas) - 1
            cut = min(max(1, round(total * self.steps / max(1, self.steps + self.refine))), max(1, total - 1))
            self.note(f"{follows} is on: its {total} step(s) are split into {cut} at the small size and {total - cut} at the full size. "
                      "The schedule is cut by these settings and is not the one the adapter was trained for."
                      + (f" The sampler and scheduler set for the full size are not used: {follows} brings its own."
                         if self.sampler2 or self.scheduler2 else ""))
        elif self.refine:
            # Keep the split tied to the module's requested counts, regardless of the incoming scheduler's length.
            count = self.steps + self.refine
            sigmas = grid_for(count)
        total = len(sigmas) - 1
        if not follows:
            cut = max(1, total - self.refine) if self.refine and self.finish else self.steps
        if total < 2 or cut >= total:
            return f"the run has {total} step(s), too few to cut after {cut}"
        grid = R.small_grid(h, w, self.size)
        if grid == (h, w):
            return "the first stage would be as large as the full picture"
        clean_handoff = self.finish and self.refine and not follows
        first = sigmas[:cut + 1]
        if clean_handoff:
            first = grid_for(self.steps)
        second = R.backed_up(sigmas, cut, self.back_up, self.start, clean_handoff=clean_handoff)
        if self.start and abs(float(second[0]) - self.start) > 1e-4:
            stop = 0.0 if clean_handoff else float(sigmas[cut])
            self.note(f"start level {self.start:g} not used as set: the first stage stops at {stop:.2f}, so "
                      + (f"a level below it cannot take noise away and the full size starts at {float(second[0]):.2f}"
                         if self.start <= stop else f"the full size starts at {float(second[0]):.2f}, just short of "
                                                    f"the previous step's own level"))
        scheduler2 = "" if follows else self.scheduler2
        balanced_tail = balanced if not scheduler2 else scheduler2 == "h3_balanced" and sampling is not None
        if balanced_tail:
            second = schedules.h3_balanced(sampling, len(second) - 1, float(second[0]))
        elif scheduler2 and sampling is not None:
            own = R.whole_range(schedules.SCHEDULES[scheduler2](sampling, total), total)[cut:]
            got = R.joined(own, second)
            if got is None:
                self.note(f"the full size's scheduler {scheduler2} cannot join the hand-over, so the first "
                          f"stage's is used")
            else:
                second = got
        return {"first": first, "second": second, "cut": cut, "grid": grid, "balanced_tail": balanced_tail}

    def _c2s_plan(self, sigmas, h, w, frames):
        from . import c2s
        t = int(frames or 1)
        self.spec = c2s.fitted() if self.learned else {**c2s.WAN_VIDEO, "runs": 0}
        grids = c2s.plan(sigmas, h, w, t, self.spec, self.delta, self.lowest, self.lowest_frames, self.frames)
        source = (f"H3's own spectrum from {self.spec['runs']} finished video(s)" if self.spec.get("runs")
                  else "WAN 2.2's spectrum (C2S's table)" + (" until H3 has finished a video to measure" if self.learned else ""))
        self.note(f"Coarse-to-Sparse, delta {self.delta:g}, {source} (space A {self.spec['A_sp']:.3g}, beta {self.spec['beta_sp']:.2f}; "
                  f"time A {self.spec['A_tm']:.3g}, beta {self.spec['beta_tm']:.2f}): latent grid per step "
                  + ", ".join(f"{a}x{b}x{c}" for a, b, c in grids))
        if all(g == (t, h, w) for g in grids) and not self.windowed:
            return "every step is at the full size with this delta, and the attention window is off"
        return {"c2s": True, "grids": grids, "sigmas": sigmas, "grid": grids[0][1:], "first_t": grids[0][0]}

    def window(self, t: float, grid, full, lowest_grid):
        """C2S's attention window at noise level t on the latent grid (t, h, w) -> (frames, rows, columns) in tokens, or None when the
        window is off. Each axis: one period of the highest eta-resolved frequency, never smaller than the grid at the lowest scale."""
        if not self.windowed:
            return None
        from . import c2s
        g = c2s.for_grid(self.spec or c2s.fitted(), full[1], full[2], full[0])
        tok = (grid[0], grid[1] // 2, grid[2] // 2)
        low = (lowest_grid[0], lowest_grid[1] // 2, lowest_grid[2] // 2)
        short = min(tok[1], tok[2])
        rows = c2s.window(t, g["A_sp"], g["beta_sp"], self.eta, short, low[1], tok[1])
        cols = c2s.window(t, g["A_sp"], g["beta_sp"], self.eta, short, low[2], tok[2])
        frames = c2s.window(t, g["A_tm"], g["beta_tm"], self.eta, tok[0], low[0]) if tok[0] > 1 else 1
        return (frames, rows, cols)

    def _steppe_plan(self, sigmas, h, w):
        """The whole schedule at half the width and height (the grid Steppe doubles back); None when only
        the frame rate is doubled: the run keeps its size and is plain."""
        if not self.steppe_size:
            return None
        grid = self._half(h, w)
        if grid[0] >= h and grid[1] >= w:
            return "the picture is too small to draw at half the size"
        return {"first": sigmas, "second": None, "cut": len(sigmas) - 1, "grid": grid, "steppe": True}

    def steppe_finish(self, video, h, w, seed=0):
        """The Steppe step: the run's finished video latent [1, 24, T, h1, w1] -> (the latent made twice as big and/or twice the frame rate,
        cropped to the full grid h x w, whether the frame rate doubled). The caller decodes it."""
        import torch
        from .steppe.sampling import UpscaleSettings
        net, use = self.steppe
        spatial = self.steppe_size and tuple(video.shape[-2:]) != (h, w)
        temporal = self.steppe_frames
        if not spatial and not temporal:
            return video, False
        frames = video.shape[2]
        if temporal and (frames < 7 or (frames - 2) % 5):
            self.note(f"Steppe: the frame rate was not doubled, the clip has {frames} latent frames and Steppe needs 2 + 5n, at least 7 (22 frames)")
            temporal = False
            if not spatial:
                return video, False
        sharp = float(self.values.get("steppe_sharpness", -1.0))
        settings = UpscaleSettings(spatial=spatial, temporal=temporal, hff=sharp if sharp >= 0 else None,
                                   steps=int(self.values.get("steppe_steps", 0)) or None, seed=int(seed))
        with use(), torch.inference_mode():
            device = next(net.model.parameters()).device
            up = net.upscale(video.float(), settings, device)
        if spatial:
            up = up[..., :h, :w].contiguous()
        return up.to(video.dtype), temporal

    def stepper(self, default):
        if not self.sampler2:
            return default
        from backend.sampling import steppers
        return steppers.STEPPERS[self.sampler2]

    def enlarge(self, video, h, w):
        """The hand-over: the first stage's clean guess at the full grid. The upscaler's learned resize at the ratio
        that gets nearest, then a bicubic trim to the exact grid; without one, the chosen filter."""
        if self.upscaler is None:
            return R.resize_video(video, h, w, "bicubic" if self.method == "spectral" else self.method)     # spectral only where a noisy state is handed over
        ratio = (h / video.shape[-2] + w / video.shape[-1]) / 2.0
        if ratio <= 1.0:
            return video
        import torch
        net = self.upscaler
        dtype = next(net.parameters()).dtype
        with self.use(), torch.inference_mode():
            device = next(net.parameters()).device
            up = net.funui_latent_upscale(video.to(device=device, dtype=dtype), scale=ratio)
        return R.resize_video(up.to(device=video.device, dtype=video.dtype), h, w)


def _load_upscaler(path):
    import torch
    from safetensors.torch import load_file
    from .latent_upscaler import from_state_dict, is_h3_latent_upscaler
    sd = load_file(str(path), device="cpu")
    if not is_h3_latent_upscaler(sd):
        newer = (" It looks like the newer attention-based H3 upscaler, which FunUI cannot build yet."
                 if any(str(k).startswith("base.") for k in sd) else "")
        raise ValueError(f"{path.name} is not a MiniMax H3 latent upscaler.{newer}")
    return from_state_dict(sd, dtype=torch.float32)


def _load_steppe(run):
    """-> (the loaded Steppe upscaler, a function giving its memory context)."""
    from .steppe import load as L
    sha = run.settings.get("steppe_file") or ""
    if not sha:
        raise ValueError("Two stages: the Steppe upscaler is chosen but no file is picked.")
    path = Path(run.ctx.model_file(sha))
    why = L.is_h3_video_upscaler(path)
    if why:
        raise ValueError(f"Two stages: {path.name}: {why}.")
    import torch
    net, parts = run.ctx.extra(("two_stage", "steppe", sha), lambda: L.load(path, torch.bfloat16 if torch.cuda.is_available() else torch.float32),
                               lambda net: {"two_stage.steppe": net.model})
    name = parts["two_stage.steppe"]
    return net, (lambda: run.ctx.memory.use(name))


def _stops(exc) -> bool:
    """A stop, a cancel or running out of memory is not a refused file: it goes on up."""
    return isinstance(exc, (MemoryError, KeyboardInterrupt)) or type(exc).__name__ in ("OutOfMemoryError", "OutOfMemory", "Cancelled", "Paused", "_Stop", "JobFailed")


def sample(run) -> None:
    s = run.settings
    finishes = run.values.get("finishes")             # a model that cannot finish every way says which ways it can
    if finishes and s.get("finish_by", "sampling") not in finishes:
        run.note("Steppe and Growing picture work on MiniMax H3 only: the run finishes with a second sampling pass")
        s = {**s, "finish_by": "sampling"}
    steppe = None
    if s.get("finish_by") == "steppe":
        try:
            steppe = _load_steppe(run)
        except Exception as exc:
            if _stops(exc):
                raise
            run.note(f"the Steppe upscaler was left out: {exc}. The run finishes with a second sampling pass instead.")
            s = {**s, "finish_by": "sampling"}
    upscaler, use = None, None
    if s.get("resize") == "upscaler" and s.get("finish_by", "sampling") == "sampling":
        try:
            sha = s.get("upscaler") or ""
            if not sha:
                raise ValueError("the latent upscaler is chosen but no file is picked")
            path = Path(run.ctx.model_file(sha))
            own = run.values.get("load_upscaler")                  # (its name, the loader) of a model with an upscaler of its own
            key = ("two_stage", "upscaler", sha, *([own[0]] if own else []))
            load = own[1] if own else _load_upscaler
            upscaler, parts = run.ctx.extra(key, lambda: load(path), lambda net: {"two_stage.upscaler": net})
            name = parts["two_stage.upscaler"]
            use = lambda: run.ctx.memory.use(name)
        except Exception as exc:          # a refused file is the file's problem, not the module's: the run goes on without it
            if _stops(exc):
                raise
            run.note(f"the latent upscaler was left out: {exc}. The hand-over is enlarged by Bicubic instead.")
            s = {**s, "resize": "bicubic"}
            upscaler, use = None, None
    stages = Stages(s, run.note, upscaler, use, steppe)
    stages.values = run.values
    if steppe is not None:
        stages.values.update({"steppe_sharpness": s.get("steppe_sharpness", -1.0), "steppe_steps": s.get("steppe_steps", 0)})
        run.values["stages"] = stages
        what = " and ".join(x for x, on in (("twice the size", stages.steppe_size), ("twice the frame rate", stages.steppe_frames)) if on) or "nothing"
        run.note(f"the whole schedule is drawn{' at half the size' if stages.steppe_size else ''}, then Steppe ({steppe[0].info['name'] or 'upscaler'}) makes it {what}; no second sampling")
        return
    run.values["stages"] = stages
    if stages.c2s:
        run.note(f"Coarse-to-Sparse: each step's grid comes from the model's spectrum (delta {stages.delta:g}, down to {stages.lowest:.0%} of the size"
                 + (f" and {stages.lowest_frames:.0%} of the latent frames" if stages.frames else "")
                 + "), grids grow by the spectral hand-over"
                 + (f", attention window by eta {stages.eta:g}" if stages.windowed else ", full attention"))
        return
    if run.values.get("few_step") or run.values.get("own_steps"):                    # its steps are split when the run starts, and the note is written then
        return
    finished = stages.finish and stages.refine
    how = (f"enlarged by {Path(run.ctx.model_file(s['upscaler'])).name}" if upscaler is not None
           else "enlarged by bicubic (Spectral grows the noise of an unfinished picture, and this one is finished)" if finished and stages.method == "spectral"
           else f"enlarged by {stages.method}")
    run.note(f"{'the whole schedule in ' if finished else 'first '}{stages.steps} step(s) at {stages.size:.0%} of "
             f"the size, then {stages.refine} at the full size, {how}"
             + (f", full size by {'/'.join(x for x in (stages.sampler2, stages.scheduler2) if x)}"
                if stages.sampler2 or stages.scheduler2 else ""))
