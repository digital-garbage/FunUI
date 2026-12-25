"""Detail on the guidance difference: unsharp mask (a gaussian, sigma 1) on cond - uncond, then the usual guided mix."""

import torch


def kernel(radius: int, strength: float, like: torch.Tensor) -> torch.Tensor:
    """(2r+1)^2 kernel summing to 1 that is x + strength * (x - blur(x)): sharpening for strength > 0."""
    size = int(radius) * 2 + 1
    ax = torch.arange(size, dtype=torch.float32) - int(radius)
    g = torch.exp(-(ax[:, None] ** 2 + ax[None, :] ** 2) / 2.0)
    g = g / g.sum()
    k = -g * float(strength)
    k[int(radius), int(radius)] += 1.0 + float(strength)
    return k.to(device=like.device, dtype=like.dtype)


def unsharp(x: torch.Tensor, radius: int, alpha: float) -> torch.Tensor:
    radius = max(0, min(radius, x.shape[-1] - 1, x.shape[-2] - 1))          # a small picture has no room to mirror more than its own side
    k = kernel(radius, alpha * 10.0, x)
    channels = x.shape[1]
    weight = k[None, None].expand(channels, 1, -1, -1)
    padded = torch.nn.functional.pad(x, (radius,) * 4, mode="reflect")
    return torch.nn.functional.conv2d(padded, weight, groups=channels)


def sample(run) -> None:
    amount = float(run.settings.get("amount", 0.4))
    radius = int(run.settings.get("radius", 5))
    if amount == 0.0:
        run.note("enabled at amount 0, which changes nothing")
        return
    sharpening = amount > 0

    def mix(cond_out, uncond_out, scale):
        changed = unsharp(cond_out - uncond_out, radius, abs(amount)) + uncond_out
        cond = changed if sharpening else 2 * cond_out - changed
        return uncond_out + (cond - uncond_out) * scale

    run.hooks.add("guidance", mix)
    run.note(f"{'sharpening' if sharpening else 'softening'} by {abs(amount):g} at spread {radius}")
