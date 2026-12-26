"""LTX's video autoencoder (LTX 2.3 and 2.5), in plain torch.

Ported from ComfyUI (GPL-3.0), comfy/ldm/lightricks/vae/causal_video_autoencoder.py, with the same weight names. The layout
is read from the file's header ("config" -> "vae"): a list of blocks for the encoder and one for the decoder. A latent frame
stands for eight video frames (the first for one), a latent pixel for 32 x 32 pixels.

The encoder looks only backwards in time (causal); the convolution decoder looks both ways. LTX 2.5 also ships a file
whose decoder is a small diffusion model instead (diffusion_decoder.py), with the same encoder.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .diffusion_decoder import DiffusionDecoder

__all__ = ["VideoVAE"]

LATENT_CHANNELS = 128


class CausalConv3d(nn.Module):
    """3x3x3 convolution that pads time by repeating the edge frames: two in front (causal), or one on each side."""

    def __init__(self, channels_in, channels_out, stride=1, padding_mode="zeros", **kw):
        super().__init__()
        self.conv = nn.Conv3d(channels_in, channels_out, 3, stride=stride, padding=(0, 1, 1), padding_mode=padding_mode, **kw)

    def forward(self, x, causal=True):
        first, last = x[:, :, :1], x[:, :, -1:]
        x = torch.cat([first, first, x] if causal else [first, x, last], dim=2)
        return self.conv(x)


def pixel_norm(x):
    return x / torch.sqrt(torch.mean(x ** 2, dim=1, keepdim=True) + 1e-8)


class ResnetBlock(nn.Module):
    def __init__(self, channels, padding_mode, **kw):
        super().__init__()
        self.conv1 = CausalConv3d(channels, channels, padding_mode=padding_mode, **kw)
        self.conv2 = CausalConv3d(channels, channels, padding_mode=padding_mode, **kw)

    def forward(self, x, causal):
        h = self.conv1(F.silu(pixel_norm(x)), causal)
        return x + self.conv2(F.silu(pixel_norm(h)), causal)


class ResnetStack(nn.Module):
    def __init__(self, channels, layers, padding_mode, **kw):
        super().__init__()
        self.res_blocks = nn.ModuleList([ResnetBlock(channels, padding_mode, **kw) for _ in range(layers)])

    def forward(self, x, causal):
        for block in self.res_blocks:
            x = block(x, causal)
        return x


def space_to_depth(x, stride):
    """[B, C, T*pt, H*ph, W*pw] -> [B, C*pt*ph*pw, T, H, W]."""
    pt, ph, pw = stride
    b, c, t, h, w = x.shape
    x = x.reshape(b, c, t // pt, pt, h // ph, ph, w // pw, pw)
    return x.permute(0, 1, 3, 5, 7, 2, 4, 6).reshape(b, c * pt * ph * pw, t // pt, h // ph, w // pw)


def depth_to_space(x, stride):
    """The reverse of space_to_depth."""
    pt, ph, pw = stride
    b, c, t, h, w = x.shape
    c //= pt * ph * pw
    x = x.reshape(b, c, pt, ph, pw, t, h, w)
    return x.permute(0, 1, 5, 2, 6, 3, 7, 4).reshape(b, c, t * pt, h * ph, w * pw)


class Downsample(nn.Module):
    """Halve the chosen axes: a convolution folded into channels, plus the average of the folded input as a shortcut."""

    def __init__(self, channels_in, channels_out, stride, padding_mode, **kw):
        super().__init__()
        self.stride = stride
        self.group = channels_in * math.prod(stride) // channels_out
        self.conv = CausalConv3d(channels_in, channels_out // math.prod(stride), padding_mode=padding_mode, **kw)

    def forward(self, x, causal):
        if self.stride[0] == 2:                                  # so that 1 + 8n frames halve to 1 + 4n
            x = torch.cat([x[:, :, :1], x], dim=2)
        folded = space_to_depth(x, self.stride)
        b, c, t, h, w = folded.shape
        shortcut = folded.reshape(b, c // self.group, self.group, t, h, w).mean(dim=2)
        return space_to_depth(self.conv(x, causal), self.stride) + shortcut


class Upsample(nn.Module):
    """Double the chosen axes: a convolution whose channels unfold into pixels."""

    def __init__(self, channels, stride, reduction, padding_mode, **kw):
        super().__init__()
        self.stride = stride
        self.conv = CausalConv3d(channels, math.prod(stride) * channels // reduction, padding_mode=padding_mode, **kw)

    def forward(self, x, causal):
        x = depth_to_space(self.conv(x, causal), self.stride)
        return x[:, :, 1:] if self.stride[0] == 2 else x         # the first latent frame stays one frame


STRIDES = {"space": (1, 2, 2), "time": (2, 1, 1), "all": (2, 2, 2)}


def _block(entry):
    name, params = entry
    return name, ({"num_layers": params} if isinstance(params, int) else params)


class Encoder(nn.Module):
    def __init__(self, blocks, base, patch_size, padding_mode, **kw):
        super().__init__()
        self.patch_size = patch_size
        channels = base
        self.conv_in = CausalConv3d(3 * patch_size ** 2, channels, padding_mode=padding_mode, **kw)
        self.down_blocks = nn.ModuleList()
        for entry in blocks:
            name, params = _block(entry)
            if name == "res_x":
                self.down_blocks.append(ResnetStack(channels, params["num_layers"], padding_mode, **kw))
            elif name in ("compress_space_res", "compress_time_res", "compress_all_res"):
                out = channels * params.get("multiplier", 2)
                self.down_blocks.append(Downsample(channels, out, STRIDES[name.split("_")[1]], padding_mode, **kw))
                channels = out
            else:
                raise ValueError(f"FunUI does not read this video VAE: its encoder has a {name!r} block.")
        self.conv_out = CausalConv3d(channels, LATENT_CHANNELS + 1, padding_mode=padding_mode, **kw)   # the means and one spread

    def forward(self, x):
        """[B, 3, F, H, W] pictures in -1..1 -> [B, 128, f, H/32, W/32] means."""
        p = self.patch_size
        b, c, f, h, w = x.shape                                  # width goes first within a patch's channels
        x = x.reshape(b, c, f, h // p, p, w // p, p).permute(0, 1, 6, 4, 2, 3, 5).reshape(b, c * p * p, f, h // p, w // p)
        x = self.conv_in(x)
        for block in self.down_blocks:
            x = block(x, True)
        return self.conv_out(F.silu(pixel_norm(x)))[:, :LATENT_CHANNELS]


class Decoder(nn.Module):
    def __init__(self, blocks, base, patch_size, padding_mode, causal, **kw):
        super().__init__()
        self.patch_size, self.causal = patch_size, causal
        channels = base
        for entry in blocks:
            name, params = _block(entry)
            if params.get("inject_noise") or name not in ("res_x", "compress_space", "compress_time", "compress_all"):
                raise ValueError(f"FunUI does not read this video VAE: its decoder has a {name!r} block it cannot run.")
            if name != "res_x":
                channels *= params.get("multiplier", 1)
        self.conv_in = CausalConv3d(LATENT_CHANNELS, channels, padding_mode=padding_mode, **kw)
        self.up_blocks = nn.ModuleList()
        for entry in reversed(blocks):
            name, params = _block(entry)
            if name == "res_x":
                self.up_blocks.append(ResnetStack(channels, params["num_layers"], padding_mode, **kw))
                continue
            if params.get("residual"):
                raise ValueError("FunUI does not read this video VAE: it has a residual upsampling block.")
            reduction = params.get("multiplier", 1)
            self.up_blocks.append(Upsample(channels, STRIDES[name.split("_")[1]], reduction, padding_mode, **kw))
            channels //= reduction
        self.conv_out = CausalConv3d(channels, 3 * patch_size ** 2, padding_mode=padding_mode, **kw)

    def forward(self, x):
        """[B, 128, f, h, w] -> [B, 3, 8f - 7, 32h, 32w] pictures in about -1..1."""
        x = self.conv_in(x, self.causal)
        for block in self.up_blocks:
            x = block(x, self.causal)
        x = self.conv_out(F.silu(pixel_norm(x)), self.causal)
        p = self.patch_size
        b, c, f, h, w = x.shape
        c //= p * p
        return x.reshape(b, c, p, p, f, h, w).permute(0, 1, 4, 5, 3, 6, 2).reshape(b, c, f, h * p, w * p)


class Statistics(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        self.register_buffer("std-of-means", torch.empty(LATENT_CHANNELS, **kw))
        self.register_buffer("mean-of-means", torch.empty(LATENT_CHANNELS, **kw))

    def _both(self, x):
        return tuple(self.get_buffer(n).to(x).view(1, -1, 1, 1, 1) for n in ("std-of-means", "mean-of-means"))

    def normalize(self, x):
        std, mean = self._both(x)
        return (x - mean) / std

    def un_normalize(self, x):
        std, mean = self._both(x)
        return x * std + mean


class VideoVAE(nn.Module):
    def __init__(self, config, dtype=None, device=None):
        super().__init__()
        diffusion = config.get("_class_name") == "CausalDiffusionVAE"
        if diffusion:                                            # LTX 2.5: the encoder's settings are in their own group
            encoder = config["encoder"]
            blocks, base, log_var = encoder["blocks"], encoder.get("base_channels", 128), ("constant",)
        else:
            encoder = config
            blocks, base = config.get("encoder_blocks"), config.get("encoder_base_channels", 128)
            log_var = ("uniform",)
        if config.get("timestep_conditioning") or encoder.get("norm_layer") != "pixel_norm" or encoder.get("latent_log_var") not in log_var:
            raise ValueError("FunUI does not read this video VAE: it is neither the LTX 2.3 nor the LTX 2.5 layout.")
        kw = {"dtype": dtype, "device": device}
        padding = encoder.get("spatial_padding_mode", "zeros")
        patch = encoder.get("patch_size", 4)
        self.encoder = Encoder(blocks, base, patch, padding, **kw)
        if diffusion:
            self.decoder = DiffusionDecoder(config["decoder"], LATENT_CHANNELS, **kw)
        else:
            self.decoder = Decoder(config["decoder_blocks"], config.get("decoder_base_channels", 128), patch, padding,
                                   config.get("causal_decoder", False), **kw)
        self.per_channel_statistics = Statistics(**kw)

    def encode(self, pictures):
        """Pictures [B, 3, F, H, W] in -1..1, F = 1 + 8n (extra frames are cut) -> normalized latent."""
        frames = 1 + max(0, pictures.shape[2] - 1) // 8 * 8
        return self.per_channel_statistics.normalize(self.encoder(pictures[:, :, :frames]))

    def decode_bytes_per_pixel(self, latent) -> int:
        """What one output pixel and frame needs on the card in bf16; the run cuts the clip into tiles only when the whole does not
        fit. The convolutional layout traces to about 96; the rest is room for the kernels' own scratch."""
        return self.decoder.bytes_per_pixel(latent) if isinstance(self.decoder, DiffusionDecoder) else 150

    def decode(self, latent):
        return self.decoder(self.per_channel_statistics.un_normalize(latent))


# --- decoding a clip in overlapping pieces ----------------------------------------------------------

def _starts(size, tile, overlap):
    """Where the tiles of one axis begin: they cover `size`, each sharing at least `overlap` with the one before."""
    if size <= tile:
        return [0]
    count = -(-(size - overlap) // (tile - overlap))
    return [round(i * (size - tile) / (count - 1)) for i in range(count)]


def _ramp(length, lead, tail):
    """Weights along one axis of a tile: rising over the first `lead` samples and falling over the last `tail`."""
    w = torch.ones(length)
    if lead:
        w[:lead] = torch.arange(1, lead + 1) / (lead + 1)
    if tail:
        w[-tail:] = torch.minimum(w[-tail:], torch.arange(tail, 0, -1) / (tail + 1))
    return w


def decode_tiled(vae, latent, tile=(16, 16, 16), overlap=(2, 4, 4), check=lambda: None):
    """vae.decode() in overlapping tiles of the latent (frames, rows, columns), blended; the result is on the CPU.

    A later piece of time reads its first latent frame as a single picture, which belongs to the last of the eight frames
    that latent frame covers; the overlap before it takes its place in the blend."""
    b, _, frames, height, width = latent.shape
    sizes = (frames, height, width)
    tile = tuple(min(t, s) for t, s in zip(tile, sizes))
    starts = [_starts(s, t, o) for s, t, o in zip(sizes, tile, overlap)]
    total = weight = None
    for ti, t0 in enumerate(starts[0]):
        for hi, h0 in enumerate(starts[1]):
            for wi, w0 in enumerate(starts[2]):
                check()
                piece = vae.decode(latent[:, :, t0:t0 + tile[0], h0:h0 + tile[1], w0:w0 + tile[2]]).float().cpu()
                if total is None:
                    total = torch.zeros(b, piece.shape[1], 8 * frames - 7, height * 32, width * 32)
                    weight = torch.zeros(1, 1, *total.shape[2:])
                ramps = []
                for axis, (index, start, scale) in enumerate(((ti, t0, 8), (hi, h0, 32), (wi, w0, 32))):
                    here = starts[axis]
                    lead = 0 if index == 0 else max(0, here[index - 1] + tile[axis] - start) * scale
                    tail = 0 if index == len(here) - 1 else max(0, start + tile[axis] - here[index + 1]) * scale
                    if axis == 0:                               # the piece starts 7 frames into its first latent frame
                        lead, tail = max(0, lead - 7), tail
                    ramps.append(_ramp(piece.shape[2 + axis], lead, tail))
                mask = ramps[0][:, None, None] * ramps[1][None, :, None] * ramps[2][None, None, :]
                where = (slice(None), slice(None), slice(8 * t0, 8 * t0 + piece.shape[2]),
                         slice(32 * h0, 32 * h0 + piece.shape[3]), slice(32 * w0, 32 * w0 + piece.shape[4]))
                total[where] += piece * mask
                weight[where] += mask
    return total / weight
