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
        self.weight = 0.15 * agreement
        delta = 0.08 * agreement * common * detail.sign()
        return rebuild((video.float() + delta).to(video.dtype))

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
