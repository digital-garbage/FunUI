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
