"""CrispVAE extensions to the H3 Sol decoder.

Adapted for FunUI from indhic-ai/MiniMax-H3-CrispVAE, ComfyUI-H3-CrispVAE
(crispvae.py and comfy_fast.py, GPL-3.0). The decoder owns the weights.
All temporal state belongs to a single call to iter_decode.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .vae import Conv2d, GroupNorm, Linear, unpatchify


def config(metadata, layers):
    """The published decoder uses two taps, before layer 20 and before norm_out."""
    meta = metadata or {}
    tap = int(meta.get("tela.tap_at", 20 if layers == 24 else layers // 2))
    dilations = tuple(int(d) for d in meta.get("tela.q_dil", "1,1,2,4").split(","))
    depth = int(meta.get("tela.f_depth", 1))
    if not 0 <= tap < layers or int(meta.get("tela.num_layers", layers)) != layers:
        raise ValueError("CrispVAE layer count or anchor tap does not match the decoder.")
    if depth != 1 or len(dilations) != 4 or any(d < 1 for d in dilations):
        raise ValueError("Invalid CrispVAE detail head configuration.")
    return tap, dilations, depth


class ContentAnchor(nn.Module):
    """Per-site summary over all latent frames, excluding the register rows."""

    def __init__(self, dim):
        super().__init__()
        self.k_proj = Linear(dim, 256, bias=False)
        self.query = nn.Parameter(torch.empty(4, 64))
        self.proj = Linear(dim * 3, 512)
        self.convs = nn.ModuleList(Conv2d(512, 512, 3, padding=1) for _ in range(3))
        self.norms = nn.ModuleList(GroupNorm(32, 512) for _ in self.convs)

    def forward(self, x, rows, registers, height, width):
        # Reuse the initial embeddings in the Sol ring decoder's residual stream.
        # Only the four scores per site need to be kept for the entire clip.
        sites, dim = height * width, x.shape[-1]
        blocks = [x[start:end - registers].view(-1, sites, dim) for start, end in rows]
        scores = []
        for block in blocks:
            keys = self.k_proj(block).unflatten(-1, (4, 64))
            scores.append((keys * self.query.to(keys)).sum(-1).float() / 8.)
        weights = torch.cat(scores).softmax(0)
        total, squares, pooled = torch.zeros(3, sites, dim, device=x.device, dtype=torch.float32)
        offset = 0
        for block in blocks:
            values = block.float()
            total.add_(values.sum(0))
            squares.add_(values.square().sum(0))
            w = weights[offset:offset + len(block), :, :, None]
            pooled.add_((values.unflatten(-1, (4, -1)) * w).sum(0).flatten(1))
            offset += len(block)
        mean = total / offset
        std = (squares / offset - mean.square()).clamp_min_(0).add_(1e-6).sqrt_()
        summary = self.proj(torch.cat((mean, std, pooled), -1).to(x.dtype))
        a = summary.t().reshape(1, 512, height, width)
        for conv, norm in zip(self.convs, self.norms):
            a = a + F.silu(norm(conv(a)))
        return a.flatten(2)[0].t()


def inject(decoder, x, rows, anchor, index):
    for start, end in rows:
        h = x[start:end - decoder.num_global].view(-1, len(anchor), decoder.dim)
        a = anchor.expand(len(h), -1, -1)
        gate = decoder.tap_gate[index](torch.cat((h, a), -1)).sigmoid()
        h.add_(decoder.tap_up[index](gate * a))


def _history(x, state, layer):
    # The first frame supplies the missing past. Clone so two retained frames
    # never keep the entire previous batch of feature maps alive.
    previous = state.get(layer)
    if previous is None:
        previous = x[:1].expand(2, -1, -1, -1)
    sequence = torch.cat((previous, x))
    state[layer] = sequence[-2:].clone()
    return sequence


class TemporalMix(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.mix = Conv2d(3 * channels, channels, 1)

    def forward(self, x, state):
        seq = _history(x, state, self)
        return self.mix(torch.cat((seq[:-2], seq[1:-1], seq[2:]), 1))


class TemporalDepthwise(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.w = nn.Parameter(torch.empty(3, channels, 1, 1))

    def forward(self, x, state):
        seq = _history(x, state, self)
        past, last, now = self.w.to(x)
        return (x * now).addcmul_(seq[1:-1], last).addcmul_(seq[:-2], past)


class DenseBlock(nn.Module):
    def __init__(self, channels, groups, dilation=1):
        super().__init__()
        self.conv = Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.tconv = TemporalMix(channels)
        self.norm = GroupNorm(groups, channels)

    def forward(self, x, state):
        return x + F.silu(self.norm(self.tconv(self.conv(x), state)))


class FullBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.dw = Conv2d(16, 16, 3, padding=1, groups=16)
        self.tdw = TemporalDepthwise(16)
        self.pw1 = Conv2d(16, 32, 1)
        self.pw2 = Conv2d(32, 16, 1)

    def forward(self, x, state):
        return x + self.pw2(F.silu(self.pw1(self.tdw(self.dw(x), state))))


class DetailHead(nn.Module):
    frames = 3  # bound full-resolution feature maps independently of the block length

    def __init__(self, dim, dilations, depth):
        super().__init__()
        self.detail_in = Linear(dim, 48 * 4 ** 3)
        self.rgb_q_proj = Conv2d(3, 48, 1)
        self.q_blocks = nn.ModuleList(DenseBlock(48, 16, d) for d in dilations)
        self.up_h = Conv2d(48, 96, 1)
        self.rgb_h_proj = Conv2d(3, 24, 1)
        self.h_blocks = nn.ModuleList(DenseBlock(24, 8) for _ in range(2))
        self.up_f = Conv2d(24, 64, 1)
        self.rgb_f_proj = Conv2d(3, 16, 1)
        self.f_blocks = nn.ModuleList(FullBlock() for _ in range(depth))
        self.out_conv = Conv2d(16, 3, 3, padding=1)

    def forward(self, tokens, pixels, height, width, trim, state):
        t = len(tokens) // (height * width)
        q = unpatchify(self.detail_in(tokens)[None], 1, t, height, width, 48, 4, 4)
        q = q[0, :, trim:].transpose(0, 1)
        rgb = pixels[0].transpose(0, 1)
        for start in range(0, len(rgb), self.frames):
            base = rgb[start:start + self.frames]
            x = q[start:start + len(base)] + self.rgb_q_proj(F.avg_pool2d(base, 4))
            for layer in self.q_blocks:
                x = layer(x, state)
            x = F.pixel_shuffle(self.up_h(x), 2) + self.rgb_h_proj(F.avg_pool2d(base, 2))
            for layer in self.h_blocks:
                x = layer(x, state)
            x = F.pixel_shuffle(self.up_f(x), 2) + self.rgb_f_proj(base)
            for layer in self.f_blocks:
                x = layer(x, state)
            base.add_(self.out_conv(x))
        return pixels
