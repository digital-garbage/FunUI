"""Local contrast on decoded frames. No sampling hooks, temporal mixing or added noise."""

import torch
import torch.nn.functional as F


def idle(values):
    return not values.get("enabled") or (float(values.get("edges", 0.35)) == 0 and float(values.get("detail", 0.2)) == 0)


def sharpen(x, values):
    """A chunk of decoded RGB frames [T, H, W, 3] in 0..1."""
    f = x.permute(0, 3, 1, 2).float()
    preserve = values.get("colour", True)
    y = (f[:, :1] * 0.299 + f[:, 1:2] * 0.587 + f[:, 2:] * 0.114) if preserve else f
    # A one-pixel cross keeps the filter local and never samples another frame.
    p = F.pad(y, (1, 1, 1, 1), mode="replicate")
    a, b, c, d = p[:, :, 1:-1, :-2], p[:, :, 1:-1, 2:], p[:, :, :-2, 1:-1], p[:, :, 2:, 1:-1]
    lo = torch.minimum(y, torch.minimum(torch.minimum(a, b), torch.minimum(c, d)))
    hi = torch.maximum(y, torch.maximum(torch.maximum(a, b), torch.maximum(c, d)))
    span = hi - lo
    # Fade in above the noise floor and crossfade texture into outline gain.
    floor = 0.04 * float(values.get("noise", 0.5))
    gate = ((span - floor) / (0.02 + floor)).clamp_(0, 1)
    edge = ((span - 0.06) / 0.14).clamp_(0, 1)
    detail, outline = float(values.get("detail", 0.2)), float(values.get("edges", 0.35))
    gain = gate * (detail + (outline - detail) * edge)
    delta = (y - (a + b + c + d) * 0.25) * (2 * gain)
    if values.get("halo", True):
        delta = delta.clamp(min=lo - y, max=hi - y)
    if preserve:
        # Limit the common offset before adding it so no channel clips independently.
        r, g, b = f.split(1, dim=1)
        delta = delta.clamp(min=-torch.minimum(torch.minimum(r, g), b), max=1 - torch.maximum(torch.maximum(r, g), b))
    return (f + delta).clamp_(0, 1).permute(0, 2, 3, 1).to(x.dtype)


def post(run):
    values = run.settings
    if idle(values):
        return
    images = run.values["pictures"]
    keep = run.values.pop("keep_clean", None)
    if keep is not None:
        keep(images)
    # Bound temporary buffers even when processing a long clip in one go.
    chunk = min(8, max(1, 2_000_000 // (images.shape[1] * images.shape[2])))
    out = torch.empty_like(images)
    for i in range(0, len(images), chunk):
        out[i:i + chunk] = sharpen(images[i:i + chunk], values)
    run.values["pictures"] = out
    run.values["clarity_applied"] = True
    run.note(f"edges {values.get('edges', 0.35):g}, detail {values.get('detail', 0.2):g}")
