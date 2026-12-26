"""LTX 2.5's video decoder, in plain torch: the latent is widened into a context by four stages of transformer blocks
whose every point looks at a window around itself, and a fifth stage paints the pixels from noise in one step, guided by
that context.

Ported from ComfyUI (GPL-3.0), comfy/ldm/lightricks/vae/na_diffusion_decoder.py, with the same weight names. The window
attention and the query/key rotation are comfy-kitchen's kernels, as there; the fifth stage, which is most of the work, runs
through fast_stage.py where it can. Everything is [B, frames, rows, columns,
channels] and is worked through a few frames at a time, to keep the scratch room small.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import fast_stage
from .dit import timestep_features

__all__ = ["DiffusionDecoder"]

TOKENS_AT_ONCE = 65536
ROPE_BASE = 10000.0


def _frames_at_once(x, budget=TOKENS_AT_ONCE):
    step = max(1, budget // max(x.shape[2] * x.shape[3], 1))
    return [(t, min(t + step, x.shape[1])) for t in range(0, x.shape[1], step)]


class Linear(nn.Linear):
    def reset_parameters(self):
        return None

    def forward(self, x):
        bias = None if self.bias is None else self.bias.to(device=x.device, dtype=x.dtype)
        return F.linear(x, self.weight.to(device=x.device, dtype=x.dtype), bias)


class RMSNorm(nn.Module):
    def __init__(self, dim, **kw):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim, **kw))

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x), 1e-6)


def _rope_split(head_dim):
    """How many of a head's channels turn with the frame, the row and the column."""
    frames = (head_dim // 4) // 2 * 2
    side = (head_dim - frames) // 2
    if side % 2:
        frames -= 2
        side = (head_dim - frames) // 2
    return frames, side, side


def _rope_tables(sizes, head_dim, device):
    """Per axis, the 2x2 rotations [positions, pairs, 2, 2] of its channel pairs."""
    tables = []
    for length, dim in zip(sizes, _rope_split(head_dim)):
        inverse = (1.0 / ROPE_BASE ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim)).float().to(device)
        angles = torch.arange(length, dtype=torch.float32, device=device)[:, None] * inverse[None, :]
        cos, sin = angles.cos(), angles.sin()
        tables.append(torch.stack((cos, -sin, sin, cos), dim=-1).reshape(length, -1, 2, 2))
    return tables


def _rotations(tables, t0, t1, h, w):
    """(1, tokens, 1, head_dim / 2, 2, 2) for the frames t0..t1."""
    n = t1 - t0
    frames, rows, columns = tables
    joined = torch.cat((frames[t0:t1, None, None].expand(n, h, w, -1, 2, 2), rows[None, :h, None].expand(n, h, w, -1, 2, 2),
                        columns[None, None, :w].expand(n, h, w, -1, 2, 2)), dim=3)
    return joined.reshape(1, n * h * w, 1, -1, 2, 2)


class NeighborhoodAttention(nn.Module):
    def __init__(self, dim, window, head_dim, **kw):
        super().__init__()
        self.heads, self.head_dim, self.window = dim // head_dim, head_dim, list(window)
        self.qkv = Linear(dim, dim * 3, **kw)
        self.proj = Linear(dim, dim, **kw)
        self.q_norm = RMSNorm(head_dim, **kw)
        self.k_norm = RMSNorm(head_dim, **kw)

    def forward(self, x, prepare):
        """Adds the attention over prepare(x) to x."""
        import comfy_kitchen

        b, t, h, w, c = x.shape
        shape = (b, t, h, w, self.heads, self.head_dim)
        q, k, v = (torch.empty(shape, dtype=x.dtype, device=x.device) for _ in range(3))
        tables = _rope_tables((t, h, w), self.head_dim, x.device)
        q_scale = (self.q_norm.weight * self.head_dim ** -0.5).to(x)        # the scale goes through the rotation unchanged
        k_scale = self.k_norm.weight.to(x)
        for t0, t1 in _frames_at_once(x):
            parts = self.qkv(prepare(x[:, t0:t1])).chunk(3, dim=-1)
            for whole, part in zip((q, k, v), parts):
                whole[:, t0:t1] = part.reshape(b, t1 - t0, h, w, self.heads, self.head_dim)
            turns = _rotations(tables, t0, t1, h, w)
            for i in range(b):
                flat = (1, (t1 - t0) * h * w, self.heads, self.head_dim)
                comfy_kitchen.rms_rope_(q[i, t0:t1].view(flat), k[i, t0:t1].view(flat), turns, q_scale, k_scale)
        out = comfy_kitchen.na3d(q, k, v, self.window, None, 1.0).reshape(b, t, h, w, c)
        del q, k, v
        for t0, t1 in _frames_at_once(x):
            x[:, t0:t1] += self.proj(out[:, t0:t1])
        return x


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden, **kw):
        super().__init__()
        self.w_up = Linear(dim, hidden, bias=False, **kw)
        self.w_gate = Linear(dim, hidden, bias=False, **kw)
        self.w_down = Linear(hidden, dim, bias=False, **kw)

    def forward(self, x, prepare):
        for t0, t1 in _frames_at_once(x):
            part = prepare(x[:, t0:t1])
            x[:, t0:t1] += self.w_down(F.silu(self.w_gate(part)) * self.w_up(part))
        return x


def _hidden(dim):
    return (dim * 4 + 15) // 16 * 16


class Block(nn.Module):
    def __init__(self, dim, window, head_dim, **kw):
        super().__init__()
        self.norm1 = RMSNorm(dim, **kw)
        self.attn = NeighborhoodAttention(dim, window, head_dim, **kw)
        self.norm2 = RMSNorm(dim, **kw)
        self.mlp = SwiGLU(dim, _hidden(dim), **kw)

    def forward(self, x):
        return self.mlp(self.attn(x, self.norm1), self.norm2)


class PaintingBlock(nn.Module):
    """A block of the last stage: the context is added in, and the step's time sets the norms' scale and shift."""

    CHUNKS = 7                                                  # scale, shift and an unused gate, twice; one more unused

    def __init__(self, dim, window, head_dim, **kw):
        super().__init__()
        self.context_proj = Linear(dim, dim, **kw)
        self.scale_shift_table = nn.Parameter(torch.empty(self.CHUNKS, dim, **kw))
        self.norm1 = RMSNorm(dim, **kw)
        self.attn = NeighborhoodAttention(dim, window, head_dim, **kw)
        self.norm2 = RMSNorm(dim, **kw)
        self.mlp = SwiGLU(dim, _hidden(dim), **kw)

    def forward(self, x, context, modulation, fast=False):
        table = self.scale_shift_table.to(x)
        scale1, shift1, _, scale2, shift2, _, _ = (m + table[i] for i, m in enumerate(modulation))
        for t0, t1 in _frames_at_once(x):
            x[:, t0:t1] += self.context_proj(context[:, t0:t1])
        if fast:
            return fast_stage.feed(fast_stage.attend(x, self, scale1, shift1), self, scale2, shift2)
        x = self.attn(x, lambda s: self.norm1(s) * (1 + scale1) + shift1)
        return self.mlp(x, lambda s: self.norm2(s) * (1 + scale2) + shift2)


class Widen(nn.Module):
    """A linear layer whose channels unfold into pixels."""

    def __init__(self, channels, stride, reduction, **kw):
        super().__init__()
        self.stride = tuple(stride)
        self.proj = Linear(channels, math.prod(stride) * channels // reduction, **kw)
        self.channels_out = channels // reduction

    def forward(self, x):
        b, t, h, w, _ = x.shape
        pt, ph, pw = self.stride
        out = x.new_empty(b, t * pt, h * ph, w * pw, self.channels_out)
        for t0, t1 in _frames_at_once(x):
            n = t1 - t0
            part = self.proj(x[:, t0:t1]).reshape(b, n, h, w, self.channels_out, pt, ph, pw)
            out[:, t0 * pt:t1 * pt] = part.permute(0, 1, 5, 2, 6, 3, 7, 4).reshape(b, n * pt, h * ph, w * pw, -1)
        return out[:, 1:] if pt == 2 else out                   # the first latent frame stays one frame


class TimeEmbedder(nn.Module):
    def __init__(self, dim, **kw):
        super().__init__()
        self.mlp = nn.Sequential(Linear(256, dim, **kw), nn.SiLU(), Linear(dim, dim, **kw))


class Modulation(nn.Module):
    def __init__(self, dim, time_dim, **kw):
        super().__init__()
        self.proj = Linear(time_dim, PaintingBlock.CHUNKS * dim, **kw)


class DiffusionDecoder(nn.Module):
    def __init__(self, config, latent_channels=128, **kw):
        super().__init__()
        channels = list(config["stage_channels"])
        depths, windows = config["stage_depths"], config["stage_kernels"]
        head = config.get("head_dim", 64)
        self.patch_size = config.get("patch_size", 4)
        self.time_scale = float(config.get("timestep_scale_multiplier", 1000.0))
        steps = config.get("default_num_inference_steps", 1)
        if steps != 1 or len(channels) != len(depths) or len(windows) != len(depths):
            raise ValueError("FunUI does not read this video VAE: its decoder is not the one-step LTX 2.5 layout.")
        upsamples = config["upsamples"]
        self.frames_up = math.prod(s[0] for s, _ in upsamples)
        self.pad_frames = windows[0][0] // 2 * 2                # the last latent frame, repeated, keeps the end clean
        self.conv_in = Linear(latent_channels, channels[0], **kw)
        self.det_stages = nn.ModuleList(nn.ModuleList(Block(channels[i], windows[i], head, **kw) for _ in range(depths[i]))
                                        for i in range(len(channels) - 1))
        self.upsamples = nn.ModuleList(Widen(channels[i], *upsamples[i], **kw) for i in range(len(channels) - 1))
        last, time_dim, pixels = channels[-1], config.get("t_emb_dim", 384), 3 * self.patch_size ** 2
        self.t_embedder = TimeEmbedder(time_dim, **kw)
        self.conv_in_x_t = Linear(pixels, last, **kw)
        self.shared_adaln = Modulation(last, time_dim, **kw)
        self.diff_blocks = nn.ModuleList(PaintingBlock(last, config.get("stage5_kernel", windows[-1]), head, **kw)
                                         for _ in range(depths[-1]))
        self.norm_out = RMSNorm(last, **kw)
        self.conv_out = Linear(last, pixels, **kw)
        self.head_dim = head
        self.slow_because = ""                                  # why the fast kernels failed here once: they are not tried again

    def fast(self, x) -> bool:
        return not self.slow_because and fast_stage.usable(x, self.head_dim)

    def bytes_per_pixel(self, latent) -> int:
        """What one output pixel and frame needs on the card in bf16. The released layout traces to about 280 the plain way and to 105 in
        the fast stage's narrowest strips; the rest is room for the kernels' own scratch."""
        return 150 if self.fast(latent.new_empty(0, self.norm_out.weight.shape[0])) else 340

    def context(self, z):
        """[B, 128, f, h, w] -> what the pixels are painted from, [B, 8f - 7, 8h, 8w, channels]."""
        n = self.pad_frames
        if n:
            z = torch.cat((z, z[:, :, -1:].expand(-1, -1, n, -1, -1)), dim=2)
        x = self.conv_in(z.permute(0, 2, 3, 4, 1))
        for blocks, widen in zip(self.det_stages, self.upsamples):
            for block in blocks:
                x = block(x)
            x = widen(x)
        return x[:, :-n * self.frames_up] if n else x

    def paint(self, context, noisy, t, fast=False):
        """One step: noisy pixels [B, 3, F, H, W] and their time -> the clean pixels."""
        p = self.patch_size
        b, c, f, height, width = noisy.shape
        h, w = height // p, width // p                          # a patch's channels: colour, then column, then row
        x = context.new_empty(b, f, h, w, context.shape[-1])
        for t0, t1 in _frames_at_once(x):
            part = noisy[:, :, t0:t1].reshape(b, c, t1 - t0, h, p, w, p).permute(0, 2, 3, 5, 1, 6, 4)
            x[:, t0:t1] = self.conv_in_x_t(part.reshape(b, t1 - t0, h, w, c * p * p))
        time = self.t_embedder.mlp(timestep_features(self.time_scale * t).to(x.dtype))
        modulation = self.shared_adaln.proj(F.silu(time))
        modulation = [m[:, None, None, None] for m in modulation.chunk(PaintingBlock.CHUNKS, dim=-1)]
        for block in self.diff_blocks:
            x = block(x, context, modulation, fast)
        out = x.new_empty(b, c, f, height, width)
        for t0, t1 in _frames_at_once(x):
            part = self.conv_out(self.norm_out(x[:, t0:t1])).reshape(b, t1 - t0, h, w, c, p, p).permute(0, 4, 1, 2, 6, 3, 5)
            out[:, :, t0:t1] = part.reshape(b, c, t1 - t0, height, width)
        return out

    def forward(self, z):
        """[B, 128, f, h, w], un-normalized -> [B, 3, 8f - 7, 32h, 32w] pictures in about -1..1."""
        context = self.context(z)
        b, f, h, w, _ = context.shape
        noise = torch.Generator(device=z.device).manual_seed(0)     # the same latent always paints the same picture
        noisy = torch.randn((b, 3, f, h * self.patch_size, w * self.patch_size), dtype=z.dtype, device=z.device,
                            generator=noise)
        time = z.new_ones(b, dtype=torch.float32)
        if b == 1 and self.fast(context):
            try:
                with torch.cuda.device(z.device if z.is_cuda else -1):       # Triton runs on the current card (-1 changes nothing)
                    return self.paint(context, noisy, time, fast=True)
            except torch.OutOfMemoryError:
                raise                                           # the caller cuts the clip into pieces
            except Exception as exc:  # noqa: BLE001 -- whatever this card's compiler makes of the kernels, the plain path still works
                self.slow_because = f"{type(exc).__name__}: {str(exc)[:200]}"
        return self.paint(context, noisy, time)
