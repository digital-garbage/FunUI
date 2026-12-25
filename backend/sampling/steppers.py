"""Step loops. Each takes a denoise(x, sigma) -> x0 function and walks the schedule.

The run's hooks see every step: `step_before(i, sigma, x)` may return a new x,
`step_after(i, x, denoised)` sees the result. Both chain in the run's order.
"""

from typing import Callable, Dict, Optional

import torch

Denoise = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def _hooks(hooks, name):
    return (hooks or {}).get(name) or []


def euler(denoise: Denoise, x: torch.Tensor, sigmas: torch.Tensor, hooks: Optional[Dict] = None) -> torch.Tensor:
    s_in = x.new_ones([x.shape[0]])
    for i in range(len(sigmas) - 1):
        for hook in _hooks(hooks, "step_before"):
            changed = hook(i, sigmas[i], x)
            x = changed if changed is not None else x
        d0 = denoise(x, sigmas[i] * s_in)
        for hook in _hooks(hooks, "step_after"):
            hook(i, x, d0)
        d = (x - d0) / sigmas[i]
        x = x + d * (sigmas[i + 1] - sigmas[i])
    return x


def dpmpp_2m(denoise: Denoise, x: torch.Tensor, sigmas: torch.Tensor, hooks: Optional[Dict] = None) -> torch.Tensor:
    s_in = x.new_ones([x.shape[0]])
    sigma_fn = lambda t: t.neg().exp()
    t_fn = lambda sigma: sigma.log().neg()
    old = None
    for i in range(len(sigmas) - 1):
        for hook in _hooks(hooks, "step_before"):
            changed = hook(i, sigmas[i], x)
            x = changed if changed is not None else x
        d0 = denoise(x, sigmas[i] * s_in)
        for hook in _hooks(hooks, "step_after"):
            hook(i, x, d0)
        t, t_next = t_fn(sigmas[i]), t_fn(sigmas[i + 1])
        h = t_next - t
        if old is None or sigmas[i + 1] == 0:
            x = (sigma_fn(t_next) / sigma_fn(t)) * x - (-h).expm1() * d0
        else:
            r = (t - t_fn(sigmas[i - 1])) / h
            dd = (1 + 1 / (2 * r)) * d0 - (1 / (2 * r)) * old
            x = (sigma_fn(t_next) / sigma_fn(t)) * x - (-h).expm1() * dd
        old = d0
    return x


def _picture_only(new, old, hooks):
    """`new` for the picture, `old` for the sound, when the latent carries both (`video_of` of the run state says where the picture is)."""
    split = (hooks or {}).get("video_of")
    if split is None:
        return new
    return split(old)[1](split(new)[0])


def _dflow(order: int, ramp: bool) -> Callable:
    """Samplers for few-step distilled flow models. Order 1 is Euler. Order 2 is Adams-Bashforth 2: it reuses the last prediction for a
    second-order step with no extra model calls; `ramp` fades the second order in across the run (early noisy steps stay first order,
    late detail steps get the full second order), gentler on short schedules. Deterministic. A sound riding in the latent is stepped
    first order, because second order corrupts it. Ported from v5 (distilled_flow)."""
    def sample(denoise: Denoise, x: torch.Tensor, sigmas: torch.Tensor, hooks: Optional[Dict] = None) -> torch.Tensor:
        s_in = x.new_ones([x.shape[0]])
        steps = len(sigmas) - 1
        before = before_h = None
        for i in range(steps):
            for hook in _hooks(hooks, "step_before"):
                changed = hook(i, sigmas[i], x)
                x = changed if changed is not None else x
            sigma, to = sigmas[i], sigmas[i + 1]
            denoised = denoise(x, sigma * s_in)
            for hook in _hooks(hooks, "step_after"):
                hook(i, x, denoised)
            h = float((sigma - to).abs())
            used = denoised
            if order >= 2 and before is not None and before_h > 1e-7 and h > 1e-7:
                r = min(5.0, max(0.1, h / before_h))
                used = _picture_only(denoised * (1 + r / 2) - before * (r / 2), denoised, hooks)
                if ramp and steps > 1:
                    used = denoised + (used - denoised) * (i / (steps - 1))
            before, before_h = denoised, h
            if float(to) == 0:
                return used
            x = x + (x - used) / sigma * (to - sigma)
        return x
    return sample


def consistency(denoise, x, sigmas, hooks=None, *, detail=None):
    """Few-step consistency sampling: each step takes the clean guess, then noises it back to the next level with fresh noise
    (from a seeded generator, moved to x's device and dtype). The model's own noise scaling is needed, so a model whose run does not
    hand it over cannot use this sampler. Idea: consistency models (Song et al., arXiv 2303.01469); the four-level use follows SparkStreamer."""
    ms = (hooks or {}).get("sampling")
    if ms is None:
        raise ValueError("The consistency sampler needs the model's own noise scaling, which this model does not offer.")
    gen = torch.Generator("cpu").manual_seed(int((hooks or {}).get("seed") or 0) + 4099)
    s_in = x.new_ones([x.shape[0]])
    for i in range(len(sigmas) - 1):
        for hook in (hooks or {}).get("step_before") or []:
            changed = hook(i, sigmas[i], x)
            x = changed if changed is not None else x
        d0 = denoise(x, sigmas[i] * s_in)
        if detail is not None:
            d0 = detail.predict(d0)
        for hook in (hooks or {}).get("step_after") or []:
            hook(i, x, d0)
        nxt = sigmas[i + 1]
        if float(nxt) <= 0.0:
            x = d0
        else:
            noise = torch.randn(x.shape, generator=gen, dtype=torch.float32).to(device=x.device, dtype=x.dtype)
            if detail is not None:
                noise = detail.refresh(noise)
            x = ms.noise_scaling(nxt.reshape(1).to(x.device), noise, d0)
    return x


def h3_detail(denoise, x, sigmas, hooks=None):
    from .h3_detail import Detail
    split = (hooks or {}).get("video_of")
    stage = (hooks or {}).get("stage")
    # Leave composition alone on the smaller grid.
    detail = Detail(split) if split and (not stage or stage[2]) else None
    return h3_adaptive(denoise, x, sigmas, hooks, detail=detail)


def h3_adaptive(denoise, x, sigmas, hooks=None, *, detail=None):
    """Run Consistency with independent noise streams across H3 resolutions."""

    # Each resolution starts a new loop. Restarting the same generator would
    # replay the small grid's random numbers in a differently shaped latent.
    # Keep first-stage and single-stage output identical to Consistency.
    hooks = hooks or {}
    offset = (hooks.get("stage") or (0,))[0]
    if offset:
        seed = int(hooks.get("seed") or 0)
        hooks = {**hooks, "seed": (seed + offset * 0x9E3779B9) % (1 << 63)}
    return consistency(denoise, x, sigmas, hooks, detail=detail)


STEPPERS: Dict[str, Callable] = {"h3_detail": h3_detail, "h3_adaptive": h3_adaptive, "consistency": consistency, "euler": euler, "dpmpp_2m": dpmpp_2m,
                                 "dflow_ord1": _dflow(1, False), "dflow_ord2": _dflow(2, False), "dflow_ord2_ab2": _dflow(2, True)}


def _more() -> None:
    from . import kdiffusion
    STEPPERS.update(kdiffusion.PORTED)


_more()
