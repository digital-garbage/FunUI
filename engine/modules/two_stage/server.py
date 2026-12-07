"""At the sample station: the module hands the model a Stages object, and the model runs the two stages with it."""

from pathlib import Path

from . import resize as R


class Stages:
    """What a model that runs in stages asks: `plan(sigmas, h, w, sampling)` and `enlarge(video, h, w)`."""

    def __init__(self, settings, note, upscaler=None, use=None):
        s = settings
        self.size, self.steps = float(s.get("size", 0.7)), int(s.get("steps", 2))
        self.refine, self.finish = int(s.get("refine_steps", 3)), bool(s.get("finish_first", False))
        self.back_up, self.start = float(s.get("back_up", 0.5)), float(s.get("start_sigma", 0.0))
        self.method = s.get("resize") if s.get("resize") in R.METHODS else "bicubic"
        self.sampler2, self.scheduler2 = s.get("sampler2") or "", s.get("scheduler2") or ""
        self.note, self.upscaler, self.use = note, upscaler, use
        self.values = {}                      # the run's shared values: Few-step marks itself there, and the first and second stage then share its steps
        self.shrink_refs = bool(s.get("shrink_references", True))

    def small_ratio(self, h, w) -> float:
        """How much smaller (per side) the first stage's picture is than the full one: 1.0 when the run is not staged."""
        grid = R.small_grid(h, w, self.size)
        return 1.0 if grid == (h, w) else grid[0] / h

    def plan(self, sigmas, h, w, sampling=None):
        """-> {first, second, cut, grid} or a sentence saying why the run is not staged."""
        follows = bool(self.values.get("few_step"))
        if follows:
            # Few-step brought its own few steps: they are split between the stages in the ratio set here, not stretched to this module's own counts.
            total = len(sigmas) - 1
            cut = min(max(1, round(total * self.steps / max(1, self.steps + self.refine))), max(1, total - 1))
            self.note(f"Few-step is on: its {total} step(s) are split into {cut} at the small size and {total - cut} at the full size. "
                      "The schedule is cut by these settings and is not the one the adapter was trained for.")
        elif self.refine and not self.finish:
            sigmas = R.whole_range(sigmas, self.steps + self.refine)
        elif self.refine and self.finish and self.refine >= len(sigmas) - 1:
            sigmas = R.whole_range(sigmas, self.refine + 1)
        total = len(sigmas) - 1
        if not follows:
            cut = max(1, total - self.refine) if self.refine and self.finish else self.steps
        if total < 2 or cut >= total:
            return f"the run has {total} step(s), too few to cut after {cut}"
        grid = R.small_grid(h, w, self.size)
        if grid == (h, w):
            return "the first stage would be as large as the full picture"
        first = R.whole_range(sigmas, self.steps) if self.finish and self.refine and not follows else sigmas[:cut + 1]
        second = R.backed_up(sigmas, cut, self.back_up, self.start)
        if self.start and abs(float(second[0]) - self.start) > 1e-4:
            stop = float(sigmas[cut])
            self.note(f"start level {self.start:g} not used as set: the first stage stops at {stop:.2f}, so "
                      + (f"a level below it cannot take noise away and the full size starts at {float(second[0]):.2f}"
                         if self.start <= stop else f"the full size starts at {float(second[0]):.2f}, just short of "
                                                    f"the previous step's own level"))
        if self.scheduler2 and sampling is not None:
            from backend.sampling import schedules
            own = schedules.SCHEDULES[self.scheduler2](sampling, total)[cut:]
            got = R.joined(own, second)
            if got is None:
                self.note(f"the full size's scheduler {self.scheduler2} cannot join the hand-over, so the first "
                          f"stage's is used")
            else:
                second = got
        return {"first": first, "second": second, "cut": cut, "grid": grid}

    def stepper(self, default):
        if not self.sampler2:
            return default
        from backend.sampling import steppers
        return steppers.STEPPERS[self.sampler2]

    def enlarge(self, video, h, w):
        """The hand-over: the first stage's clean guess at the full grid. The upscaler's learned resize at the ratio
        that gets nearest, then a bicubic trim to the exact grid; without one, the chosen filter."""
        if self.upscaler is None:
            return R.resize_video(video, h, w, self.method)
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


def sample(run) -> None:
    s = run.settings
    upscaler, use = None, None
    if s.get("resize") == "upscaler":
        sha = s.get("upscaler") or ""
        if not sha:
            raise ValueError("Two stages: the latent upscaler is chosen but no file is picked.")
        path = Path(run.ctx.model_file(sha))
        key = ("two_stage", "upscaler", sha)
        upscaler, parts = run.ctx.extra(key, lambda: _load_upscaler(path), lambda net: {"two_stage.upscaler": net})
        name = parts["two_stage.upscaler"]
        use = lambda: run.ctx.memory.use(name)
    stages = Stages(s, run.note, upscaler, use)
    stages.values = run.values
    run.values["stages"] = stages
    how = f"enlarged by {Path(run.ctx.model_file(s['upscaler'])).name}" if upscaler is not None else f"enlarged by {stages.method}"
    run.note(f"{'the whole schedule in ' if stages.finish else 'first '}{stages.steps} step(s) at {stages.size:.0%} of "
             f"the size, then {stages.refine} at the full size, {how}"
             + (f", full size by {'/'.join(x for x in (stages.sampler2, stages.scheduler2) if x)}"
                if stages.sampler2 or stages.scheduler2 else ""))
