"""The SD 1.5 denoiser (a U-Net with cross-attention). Key names follow the original LDM checkpoints.

Architecture from "High-Resolution Image Synthesis with Latent Diffusion Models"
(Rombach et al., CompVis, MIT licence), written fresh for FunUI. Block hook points:
`block` is called around every input, middle and output block with its index.
"""

import math
from typing import Callable, List, Optional

import torch
from torch import nn
from torch.nn import functional as F

CH, MULT, RES, HEADS, CONTEXT, TIME = 320, (1, 2, 4, 4), 2, 8, 768, 1280
ATTN_AT = (1, 2, 4)          # downsample factors with attention


def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def norm(ch, eps=1e-5):
    return nn.GroupNorm(32, ch, eps=eps)


class ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.in_layers = nn.Sequential(norm(cin), nn.SiLU(), nn.Conv2d(cin, cout, 3, padding=1))
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(TIME, cout))
        self.out_layers = nn.Sequential(norm(cout), nn.SiLU(), nn.Identity(), nn.Conv2d(cout, cout, 3, padding=1))
        self.skip_connection = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, emb):
        h = self.in_layers(x)
        h = h + self.emb_layers(emb).to(h.dtype)[:, :, None, None]
        return self.skip_connection(x) + self.out_layers(h)


class CrossAttention(nn.Module):
    def __init__(self, dim, context_dim, attend: Callable):
        super().__init__()
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(context_dim, dim, bias=False)
        self.to_v = nn.Linear(context_dim, dim, bias=False)
        self.to_out = nn.Sequential(nn.Linear(dim, dim), nn.Identity())
        self.attend = attend

    def forward(self, x, context=None):
        context = x if context is None else context
        return self.to_out(self.attend(self.to_q(x), self.to_k(context), self.to_v(context), HEADS))


class GEGLU(nn.Module):
    def __init__(self, dim, inner):
        super().__init__()
        self.proj = nn.Linear(dim, inner * 2)

    def forward(self, x):
        x, gate = self.proj(x).chunk(2, dim=-1)
        return x * F.gelu(gate)


class FeedForward(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(GEGLU(dim, dim * 4), nn.Identity(), nn.Linear(dim * 4, dim))

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, dim, attend):
        super().__init__()
        self.attn1 = CrossAttention(dim, dim, attend)
        self.ff = FeedForward(dim)
        self.attn2 = CrossAttention(dim, CONTEXT, attend)
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)

    def forward(self, x, context):
        x = self.attn1(self.norm1(x)) + x
        x = self.attn2(self.norm2(x), context) + x
        return self.ff(self.norm3(x)) + x


class SpatialTransformer(nn.Module):
    def __init__(self, ch, attend):
        super().__init__()
        self.norm = norm(ch, eps=1e-6)
        self.proj_in = nn.Conv2d(ch, ch, 1)
        self.transformer_blocks = nn.ModuleList([TransformerBlock(ch, attend)])
        self.proj_out = nn.Conv2d(ch, ch, 1)

    def forward(self, x, context):
        b, c, h, w = x.shape
        y = self.proj_in(self.norm(x)).flatten(2).transpose(1, 2)
        for block in self.transformer_blocks:
            y = block(y, context)
        return self.proj_out(y.transpose(1, 2).reshape(b, c, h, w)) + x


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class Step(nn.ModuleList):
    """One numbered block: a sequence of layers, some of which take the time embedding or the context."""

    def forward(self, x, emb, context):
        for layer in self:
            if isinstance(layer, ResBlock):
                x = layer(x, emb)
            elif isinstance(layer, SpatialTransformer):
                x = layer(x, context)
            else:
                x = layer(x)
        return x


def sdpa(q, k, v, heads, kernel=F.scaled_dot_product_attention):
    b, n, d = q.shape
    q, k, v = (t.view(b, -1, heads, d // heads).transpose(1, 2) for t in (q, k, v))
    out = kernel(q, k, v)
    return out.transpose(1, 2).reshape(b, n, d)


class UNet(nn.Module):
    def __init__(self, attend: Callable = sdpa):
        super().__init__()
        self.time_embed = nn.Sequential(nn.Linear(CH, TIME), nn.SiLU(), nn.Linear(TIME, TIME))
        self.input_blocks = nn.ModuleList([Step([nn.Conv2d(4, CH, 3, padding=1)])])
        skips, ch, ds = [CH], CH, 1
        for level, mult in enumerate(MULT):
            for _ in range(RES):
                layers = [ResBlock(ch, CH * mult)]
                ch = CH * mult
                if ds in ATTN_AT:
                    layers.append(SpatialTransformer(ch, attend))
                self.input_blocks.append(Step(layers))
                skips.append(ch)
            if level != len(MULT) - 1:
                self.input_blocks.append(Step([Downsample(ch)]))
                skips.append(ch)
                ds *= 2
        self.middle_block = Step([ResBlock(ch, ch), SpatialTransformer(ch, attend), ResBlock(ch, ch)])
        self.output_blocks = nn.ModuleList()
        for level, mult in reversed(list(enumerate(MULT))):
            for i in range(RES + 1):
                layers = [ResBlock(ch + skips.pop(), CH * mult)]
                ch = CH * mult
                if ds in ATTN_AT:
                    layers.append(SpatialTransformer(ch, attend))
                if level and i == RES:
                    layers.append(Upsample(ch))
                    ds //= 2
                self.output_blocks.append(Step(layers))
        self.out = nn.Sequential(norm(ch), nn.SiLU(), nn.Conv2d(ch, 4, 3, padding=1))

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor, context: torch.Tensor,
                block: Optional[List[Callable]] = None) -> torch.Tensor:
        emb = self.time_embed(timestep_embedding(timesteps, CH).to(x.dtype))
        hs = []
        h = x
        index = 0

        def run(step, h_in):
            nonlocal index
            fn = lambda y: step(y, emb, context)
            for hook in block or ():
                fn = (lambda inner, hk, i: (lambda y: hk(i, y, inner)))(fn, hook, index)
            index += 1
            return fn(h_in)

        for step in self.input_blocks:
            h = run(step, h)
            hs.append(h)
        h = run(self.middle_block, h)
        for step in self.output_blocks:
            skip = hs.pop()
            h = run(step, torch.cat([h[..., :skip.shape[-2], :skip.shape[-1]], skip], dim=1))         # halving an odd side rounds up, so doubling it back is one too many
        return self.out(h)
