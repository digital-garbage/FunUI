"""The AnyFlow 2.0 curvature head: how the 128 copies of an output layer are blended for a step from t to r.

The weights are NVIDIA's own (Apache-2.0): triangular hats on [0, 1] in "progress" (1 minus the raw noise time), averaged over the
step in H3 model time, which is how the sampler moves: x += (r - t) * v. A step that has no length takes the hats at its point.
"""

import torch


def model_time(raw, shift):
    """H3 model time (0 at the noise end) of a raw noise time in [0, 1] under a flow shift."""
    raw = torch.as_tensor(raw, dtype=torch.float64)
    return 1.0 - shift * raw / (1.0 + (shift - 1.0) * raw)


def raw_time(model, shift):
    model = torch.as_tensor(model, dtype=torch.float64)
    return (1.0 - model) / (1.0 + (shift - 1.0) * model)


def hats(progress, bases):
    """The triangular weights at a point of progress. [bases]."""
    value = torch.as_tensor(progress, dtype=torch.float64).clamp(0.0, 1.0)
    centers = torch.linspace(0.0, 1.0, bases, dtype=torch.float64)
    return (1.0 - (value.unsqueeze(-1) - centers).abs() * (bases - 1)).clamp_min(0.0)


def coefficients(raw_from, raw_to, shift, bases):
    """The blend of the `bases` copies for a step from raw time `raw_from` down to `raw_to` under `shift`. float32 [bases]."""
    start = torch.as_tensor(1.0 - float(raw_from), dtype=torch.float64).clamp(0.0, 1.0)
    end = torch.as_tensor(1.0 - float(raw_to), dtype=torch.float64).clamp(0.0, 1.0)
    if float(end) < float(start) - 1e-5:
        raise ValueError("an AnyFlow step must go from noise toward the picture")
    if bases == 1:
        return torch.ones(1)
    interval = end - start
    if float(interval) < 1e-6:
        return hats(start, bases).float()
    spacing = 1.0 / (bases - 1)
    centers = torch.linspace(0.0, 1.0, bases, dtype=torch.float64)
    k = shift - 1.0

    def segment(left, right, slope, value_at_left):
        length = (right - left).clamp_min(0)
        z_left = 1 + k * (1 - left)
        z_right = z_left - k * length
        mass = shift * length / (z_left * z_right)
        beta = k * length / z_left
        small = beta.abs() < 1e-3
        safe = torch.where(small, torch.full_like(beta, 0.5), beta)
        fraction = (safe + (1 - safe) * torch.log1p(-safe)) / safe.square()          # the weighted mean position inside the segment
        fraction = torch.where(small, 0.5 + beta / 6 + beta.square() / 12 + beta.pow(3) / 20, fraction)
        return mass * (value_at_left + slope * length * fraction)

    left = torch.maximum(start, centers - spacing)
    right = torch.minimum(end, centers)
    rising = segment(left, right, 1 / spacing, 1 + (left - centers) / spacing)
    left = torch.maximum(start, centers)
    right = torch.minimum(end, centers + spacing)
    falling = segment(left, right, -1 / spacing, 1 - (left - centers) / spacing)
    z_start, z_end = 1 + k * (1 - start), 1 + k * (1 - end)
    delta = shift * interval / (z_start * z_end)
    return ((rising + falling) / delta).float()
