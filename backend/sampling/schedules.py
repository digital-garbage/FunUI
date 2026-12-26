"""Noise schedules: the list of noise levels a run walks down."""

import math
from typing import Callable, Dict

import torch


def normal(ms, steps: int) -> torch.Tensor:
    start, end = ms.timestep(ms.sigma_max), ms.timestep(ms.sigma_min)
    append_zero = True
    if math.isclose(float(ms.sigma(end)), 0, abs_tol=0.00001):
        steps += 1
        append_zero = False
    timesteps = torch.linspace(start, end, steps)
    sigmas = [float(ms.sigma(t)) for t in timesteps]
    if append_zero:
        sigmas.append(0.0)
    return torch.FloatTensor(sigmas)


def karras(ms, steps: int, rho: float = 7.0) -> torch.Tensor:
    lo, hi = float(ms.sigma_min), float(ms.sigma_max)
    ramp = torch.linspace(0, 1, steps)
    sigmas = (hi ** (1 / rho) + ramp * (lo ** (1 / rho) - hi ** (1 / rho))) ** rho
    return torch.cat([sigmas, sigmas.new_zeros([1])])


SCHEDULES: Dict[str, Callable] = {"normal": normal, "karras": karras}


def simple(ms, steps: int) -> torch.Tensor:
    """Evenly spaced picks from the model's own table of noise levels (ComfyUI's "simple")."""
    table = ms.sigmas
    stride = len(table) / steps
    sigmas = [float(table[-(1 + int(x * stride))]) for x in range(steps)]
    return torch.FloatTensor(sigmas + [0.0])


SCHEDULES["simple"] = simple


# The rest of ComfyUI's list (comfy/samplers.py, GPL-3.0, ComfyUI authors; the credits of each are in its comment).

def sgm_uniform(ms, steps: int) -> torch.Tensor:
    """`normal` without the last point: evenly spaced steps that stop one short of the end, as SGM does."""
    start, end = ms.timestep(ms.sigma_max), ms.timestep(ms.sigma_min)
    timesteps = torch.linspace(start, end, steps + 1)[:-1]
    return torch.FloatTensor([float(ms.sigma(t)) for t in timesteps] + [0.0])


def exponential(ms, steps: int) -> torch.Tensor:
    """Evenly spaced in log sigma."""
    sigmas = torch.linspace(math.log(float(ms.sigma_max)), math.log(float(ms.sigma_min)), steps).exp()
    return torch.cat([sigmas, sigmas.new_zeros([1])])


def ddim_uniform(ms, steps: int) -> torch.Tensor:
    """Evenly spaced picks from the model's table, counted up from the low end as DDIM does (ends one late-noise step above zero)."""
    table = ms.sigmas
    x = 1
    if math.isclose(float(table[x]), 0, abs_tol=0.00001):
        steps += 1
        sigs = []
    else:
        sigs = [0.0]
    stride = max(len(table) // steps, 1)
    while x < len(table):
        sigs += [float(table[x])]
        x += stride
    return torch.FloatTensor(sigs[::-1])


def beta(ms, steps: int, alpha: float = 0.6, beta_: float = 0.6) -> torch.Tensor:
    """Steps spread by a Beta(0.6, 0.6) curve over the model's table (Lee et al. 2024, arXiv 2407.12173): denser at both ends."""
    import numpy
    from scipy.stats import beta as beta_dist
    total = len(ms.sigmas) - 1
    ts = 1 - numpy.linspace(0, 1, steps, endpoint=False)
    ts = numpy.rint(beta_dist.ppf(ts, alpha, beta_) * total)
    sigs, last = [], -1
    for t in ts:
        if t != last:
            sigs += [float(ms.sigmas[int(t)])]
        last = t
    return torch.FloatTensor(sigs + [0.0])


def beta57(ms, steps: int) -> torch.Tensor:
    """RES4LYF's beta57 preset for ComfyUI's beta scheduler."""
    return beta(ms, steps, alpha=0.5, beta_=0.7)


def h3_balanced(ms, steps: int, start: float = 1.0) -> torch.Tensor:
    """Uniform progress in the mean of native time (half) and the two shifted stream clocks (one quarter each).

    At shift 12, five simple steps leave a final jump from 0.75 to zero. Giving both streams a
    vote keeps more evaluations in the tail. Invert on the CPU once, including for a partial run.
    """
    video, audio = float(ms.shift), float(ms.audio_shift)
    if steps < 1 or not 0 < start <= 1 or min(video, audio) <= 0:
        raise ValueError("H3 balanced needs positive shifts, steps and a starting noise level in (0, 1].")

    def shifted(t, shift):
        return shift * t / (1 + (shift - 1) * t)

    def progress(t):
        return (2 * t + shifted(t, video) + shifted(t, audio)) / 4

    top = shifted(start, 1.0 / video)
    targets = torch.linspace(progress(top), 0, steps + 1, dtype=torch.float64)[1:-1]
    lo, hi = torch.zeros_like(targets), torch.full_like(targets, top)
    for _ in range(40):
        mid = (lo + hi) / 2
        below = progress(mid) < targets
        lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
    return torch.cat([torch.tensor([start], dtype=torch.float32), shifted((lo + hi) / 2, video).float(), torch.zeros(1)])


def linear_quadratic(ms, steps: int, threshold_noise: float = 0.025, linear_steps=None) -> torch.Tensor:
    """Linear at first, then quadratic (Mochi, genmoai/models)."""
    if steps == 1:
        schedule = [1.0, 0.0]
    else:
        if linear_steps is None:
            linear_steps = steps // 2
        linear = [i * threshold_noise / linear_steps for i in range(linear_steps)]
        diff = linear_steps - threshold_noise * steps
        quad_steps = steps - linear_steps
        quad_coef = diff / (linear_steps * quad_steps ** 2)
        linear_coef = threshold_noise / linear_steps - 2 * diff / (quad_steps ** 2)
        const = quad_coef * (linear_steps ** 2)
        quadratic = [quad_coef * (i ** 2) + linear_coef * i + const for i in range(linear_steps, steps)]
        schedule = [1.0 - x for x in linear + quadratic + [1.0]]
    return torch.FloatTensor(schedule) * float(ms.sigma_max)


def h3_refine(ms, steps: int) -> torch.Tensor:
    """Keep linear_quadratic composition and lower the last evaluation's noise slightly."""
    grid = linear_quadratic(ms, steps)
    if steps >= 3:
        # Move at most a quarter of the preceding interval, capped at 10%.
        grid[-2] -= min(0.1 * grid[-2], 0.25 * (grid[-3] - grid[-2]))
    return grid


def kl_optimal(ms, steps: int) -> torch.Tensor:
    """Evenly spaced in arctan sigma (AUTOMATIC1111 PR 15608)."""
    lo, hi = float(ms.sigma_min), float(ms.sigma_max)
    if steps == 1:
        return torch.FloatTensor([hi, 0.0])
    idx = torch.arange(steps, dtype=torch.float).div_(steps - 1)
    sigmas = idx.new_zeros(steps + 1)
    sigmas[:-1] = (idx * math.atan(lo) + (1 - idx) * math.atan(hi)).tan_()
    return sigmas


SCHEDULES.update({"sgm_uniform": sgm_uniform, "exponential": exponential, "ddim_uniform": ddim_uniform, "beta": beta, "beta57": beta57, "h3_balanced": h3_balanced, "h3_refine": h3_refine,
                  "linear_quadratic": linear_quadratic, "kl_optimal": kl_optimal})


LTX_DISTILLED = (1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0)


def ltx_distilled(ms, steps: int) -> torch.Tensor:
    """The noise levels the distilled LTX models were made for (8 steps); another count is spread along the same curve."""
    anchors = len(LTX_DISTILLED) - 1
    out = []
    for i in range(steps + 1):
        at = i * anchors / steps
        low = min(int(at), anchors - 1)
        out.append(LTX_DISTILLED[low] + (LTX_DISTILLED[low + 1] - LTX_DISTILLED[low]) * (at - low))
    return torch.FloatTensor(out)


def ltx(ms, steps: int, max_shift: float = 2.05, base_shift: float = 0.95, terminal: float = 0.1) -> torch.Tensor:
    """LTX's own schedule, shifted more for longer and larger clips, ending at `terminal` before zero (ComfyUI's LTXVScheduler)."""
    tokens = getattr(ms, "tokens", 4096)
    slope = (max_shift - base_shift) / (4096 - 1024)
    shift = math.exp(tokens * slope + base_shift - slope * 1024)
    levels = [shift / (shift + (1.0 / s - 1.0)) for s in (1.0 - i / steps for i in range(steps))]
    if steps > 1:
        factor = (1.0 - levels[-1]) / (1.0 - terminal)
        levels = [1.0 - (1.0 - s) / factor for s in levels]
    return torch.FloatTensor(levels + [0.0])


SCHEDULES.update({"ltx_distilled": ltx_distilled, "ltx": ltx})
