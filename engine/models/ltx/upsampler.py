"""LTX's latent upscaler: a small network that doubles (or makes 1.5 times as wide and high) a video latent, in plain torch.

Ported from ComfyUI (GPL-3.0), comfy/ldm/lightricks/latent_upsampler.py, with the same weight names. It reads latents as
the video autoencoder's encoder leaves them, before they are normalized, so the autoencoder's statistics go around it.
"""

import json

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["LatentUpsampler", "load"]


class ResBlock(nn.Module):
    def __init__(self, channels, conv, **kw):
        super().__init__()
        self.conv1 = conv(channels, channels, 3, padding=1, **kw)
        self.norm1 = nn.GroupNorm(32, channels, **kw)
        self.conv2 = conv(channels, channels, 3, padding=1, **kw)
        self.norm2 = nn.GroupNorm(32, channels, **kw)

    def forward(self, x):
        return F.silu(x + self.norm2(self.conv2(F.silu(self.norm1(self.conv1(x))))))


def _per_frame(layer, x):
    b, c, f, h, w = x.shape
    y = layer(x.transpose(1, 2).reshape(b * f, c, h, w))
    return y.reshape(b, f, *y.shape[1:]).transpose(1, 2)


class Unfold(nn.Module):
    """Channels become a num x num patch of pixels."""

    def __init__(self, num):
        super().__init__()
        self.num = num

    def forward(self, x):
        return F.pixel_shuffle(x, self.num)


class Rational(nn.Module):
    """Up by `num` through the channels, then down by `den` through a fixed blur."""

    def __init__(self, channels, num, den, **kw):
        super().__init__()
        self.den = den
        self.conv = nn.Conv2d(channels, num * num * channels, 3, padding=1, **kw)
        self.pixel_shuffle = Unfold(num)
        self.blur_down = nn.Module()
        k = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0])
        self.blur_down.register_buffer("kernel", (torch.outer(k, k) / 256.0)[None, None].to(kw.get("dtype") or torch.float32))

    def forward(self, x):
        x = self.pixel_shuffle(self.conv(x))
        if self.den == 1:
            return x
        c = x.shape[1]
        return F.conv2d(x, self.blur_down.kernel.to(x).expand(c, 1, 5, 5), stride=self.den, padding=2, groups=c)


class LatentUpsampler(nn.Module):
    def __init__(self, config, dtype=None, device=None):
        super().__init__()
        if not config.get("spatial_upsample", True) or config.get("temporal_upsample", False):
            raise ValueError("This LTX upscaler adds frames; Two stages takes the one that enlarges the picture.")
        kw = {"dtype": dtype, "device": device}
        channels, mid = config.get("in_channels", 128), config.get("mid_channels", 512)
        blocks, dims = config.get("num_blocks_per_stage", 4), config.get("dims", 3)
        conv = nn.Conv2d if dims == 2 else nn.Conv3d
        self.dims = dims
        self.scale = float(config.get("spatial_scale", 2.0)) if config.get("rational_resampler") else 2.0
        self.initial_conv = conv(channels, mid, 3, padding=1, **kw)
        self.initial_norm = nn.GroupNorm(32, mid, **kw)
        self.res_blocks = nn.ModuleList([ResBlock(mid, conv, **kw) for _ in range(blocks)])
        if config.get("rational_resampler"):
            ratios = {0.75: (3, 4), 1.5: (3, 2), 2.0: (2, 1), 4.0: (4, 1)}
            if self.scale not in ratios:
                raise ValueError(f"FunUI does not read an LTX upscaler of scale {self.scale:g}.")
            self.upsampler = Rational(mid, *ratios[self.scale], **kw)
        else:
            self.upsampler = nn.Sequential(nn.Conv2d(mid, 4 * mid, 3, padding=1, **kw), Unfold(2))
        self.post_upsample_res_blocks = nn.ModuleList([ResBlock(mid, conv, **kw) for _ in range(blocks)])
        self.final_conv = conv(mid, channels, 3, padding=1, **kw)

    def forward(self, latent):
        whole = (lambda f, x: f(x)) if self.dims == 3 else _per_frame
        x = whole(lambda y: F.silu(self.initial_norm(self.initial_conv(y))), latent)
        for block in self.res_blocks:
            x = whole(block, x)
        x = _per_frame(self.upsampler, x)
        for block in self.post_upsample_res_blocks:
            x = whole(block, x)
        return whole(self.final_conv, x)


class Upscaler(nn.Module):
    """The network with the autoencoder's statistics, as Two stages calls it."""

    def __init__(self, net, std, mean):
        super().__init__()
        self.net = net
        self.register_buffer("std", std.detach().float().clone().view(1, -1, 1, 1, 1))
        self.register_buffer("mean", mean.detach().float().clone().view(1, -1, 1, 1, 1))

    def funui_latent_upscale(self, video, scale):
        """A normalized latent [B, 128, f, h, w] -> the same, `self.net.scale` times as wide and high (the caller trims to size)."""
        std, mean = self.std.to(video), self.mean.to(video)
        return (self.net(video * std + mean) - mean) / std


def load(path, statistics, dtype):
    """-> Upscaler. `statistics`: the video autoencoder's per_channel_statistics."""
    from backend import weights
    tensors, meta = weights.header(path)
    config = json.loads((meta or {}).get("config") or "{}")
    if "post_upsample_res_blocks.0.conv2.weight" not in tensors or not config:
        raise ValueError(f"{path.name} is not an LTX latent upscaler.")
    with torch.device("meta"):
        net = LatentUpsampler(config)
    sd = {k: v.to(dtype) for k, v in weights.mapped(path).items()}
    if isinstance(net.upsampler, Rational):
        sd.setdefault("upsampler.blur_down.kernel", (torch.outer(*[torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0])] * 2) / 256.0)[None, None].to(dtype))
    try:
        net.load_state_dict(sd, strict=True, assign=True)
    except RuntimeError as exc:
        raise ValueError(f"{path.name} does not fit as the LTX upscaler: {str(exc)[:300]}") from None
    std, mean = (statistics.get_buffer(n) for n in ("std-of-means", "mean-of-means"))
    return Upscaler(net.eval().requires_grad_(False), std, mean)
