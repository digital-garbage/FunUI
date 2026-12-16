"""Local video refinement for H3 Consistency. History lives for one grid only."""

import torch
import torch.nn.functional as F


def residual(video):
    # Average the four overlapping 2x2 means around each site without decimation.
    # The separable [1,2,1]/4 kernel keeps edges centred, including on odd grids.
    x = video.float()
    flat = x.flatten(0, 2).unsqueeze(1)
    mean = F.avg_pool2d(F.pad(flat, (1, 1, 1, 1), mode="replicate"), 2, 1)
    return x - F.avg_pool2d(mean, 2, 1).reshape_as(x)


def shifted_support(old, detail):
    """Find a convincing one-cell displacement within the same latent frame.

    All channels vote on a single offset for each 3x3 patch. Never copy the
    matched feature into the video or use it to correlate the noise draws.
    """
    def patch_error(diff):
        return F.avg_pool2d(diff.abs().mean(1), 3, 1, 1, count_include_pad=False).unsqueeze(1)

    center = best = patch_error(detail - old)
    match = old
    h, w = detail.shape[-2:]
    padded = F.pad(old, (1, 1, 1, 1))
    for row in range(3):
        for col in range(3):
            if row == col == 1:
                continue
            candidate = padded[..., row:row+h, col:col+w]
            error = patch_error(detail - candidate)
            match = torch.where(error < best, candidate, match)
            best = torch.minimum(best, error)

    # Require a 75% reduction in patch error. A temporal difference is only
    # evidence of change, never a source of detail for a neighbouring frame.
    change = patch_error(detail[:, :, 1:] - detail[:, :, :-1])
    change = torch.cat((change[:, :, :1], change), dim=2)
    confidence = ((center - 4 * best).clamp_min(0) / (center + 1e-6))
    confidence = confidence * (change / (center + 1e-6)).clamp_max(1)
    shared = torch.minimum(detail.abs(), match.abs())
    return confidence * (shared - (detail - match).abs()).clamp_min(0)


class Detail:
    def __init__(self, split):
        self.split = split
        self.previous = self.noise = self.weight = None

    def predict(self, clean):
        video, rebuild = self.split(clean)
        if video.ndim != 5:
            return clean
        detail = residual(video)
        old, self.previous = self.previous, detail
        if old is None:
            return clean
        # Compare predictions at the same frame, never average moving frames.
        # Only reinforce components with matching polarity and similar magnitude.
        common = torch.minimum(old.abs(), detail.abs())
        agreement = (1 - (detail - old).abs() / (common + 1e-6)).clamp_min(0)
        # Agreement alone also rewards flat patches and isolated spots. Only
        # adjust transitions with headroom on both sides in this frame.
        x = video.float()
        flat = x.flatten(0, 2).unsqueeze(1)
        high = F.max_pool2d(flat, 3, 1, 1).reshape_as(x)
        low = -F.max_pool2d(-flat, 3, 1, 1).reshape_as(x)
        room = torch.minimum(high - x, x - low)
        # Fade noise reuse on smooth ramps, where residuals are near zero.
        support = (8 * torch.minimum(common, room) / (high - low + 1e-6)).clamp_max(1)
        self.weight = 0.05 * agreement * support
        strength = 0.06 * agreement * torch.minimum(common, room)
        if detail.shape[2] > 1:
            # Only fill a deficit. A displaced match gets at most half strength.
            fallback = 0.03 * torch.minimum(shifted_support(old, detail), room)
            strength = torch.maximum(strength, fallback)
        delta = strength * detail.sign()
        return rebuild((x + delta).to(video.dtype))

    def refresh(self, fresh):
        video, rebuild = self.split(fresh)
        previous, self.noise = self.noise, video
        if self.weight is None:
            return fresh
        # Retain a small fraction of the previous draw on stable detail.
        # Keep the squared mixing coefficients summing to one.
        w = self.weight
        mixed = torch.sqrt(1 - w.square()) * video.float() + w * previous.float()
        return rebuild(mixed.to(video.dtype))
