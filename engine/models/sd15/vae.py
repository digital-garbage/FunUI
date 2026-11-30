"""The SD 1.5 image autoencoder (KL-f8). Key names follow the original LDM checkpoints."""

import torch
from torch import nn
from torch.nn import functional as F

CH, MULT, RES, Z = 128, (1, 2, 4, 4), 2, 4
SCALE = 0.18215


def norm(ch):
    return nn.GroupNorm(32, ch, eps=1e-6)


def swish(x):
    return x * torch.sigmoid(x)


class ResnetBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.norm1, self.conv1 = norm(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.norm2, self.conv2 = norm(cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.nin_shortcut = nn.Conv2d(cin, cout, 1) if cin != cout else None

    def forward(self, x):
        h = self.conv1(swish(self.norm1(x)))
        h = self.conv2(swish(self.norm2(h)))
        return (self.nin_shortcut(x) if self.nin_shortcut is not None else x) + h


class AttnBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.norm = norm(ch)
        self.q, self.k, self.v, self.proj_out = (nn.Conv2d(ch, ch, 1) for _ in range(4))

    def forward(self, x):
        h = self.norm(x)
        b, c, hh, ww = h.shape
        q, k, v = (p(h).reshape(b, 1, c, hh * ww).transpose(2, 3) for p in (self.q, self.k, self.v))
        out = F.scaled_dot_product_attention(q, k, v).transpose(2, 3).reshape(b, c, hh, ww)
        return x + self.proj_out(out)


class Down(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=0)

    def forward(self, x):
        return self.conv(F.pad(x, (0, 1, 0, 1)))


class Up(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class Mid(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.block_1, self.attn_1, self.block_2 = ResnetBlock(ch, ch), AttnBlock(ch), ResnetBlock(ch, ch)

    def forward(self, x):
        return self.block_2(self.attn_1(self.block_1(x)))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = nn.Conv2d(3, CH, 3, padding=1)
        self.down = nn.ModuleList()
        ch = CH
        for i, mult in enumerate(MULT):
            level = nn.Module()
            level.block = nn.ModuleList()
            for _ in range(RES):
                level.block.append(ResnetBlock(ch, CH * mult))
                ch = CH * mult
            if i != len(MULT) - 1:
                level.downsample = Down(ch)
            self.down.append(level)
        self.mid = Mid(ch)
        self.norm_out = norm(ch)
        self.conv_out = nn.Conv2d(ch, 2 * Z, 3, padding=1)

    def forward(self, x):
        h = self.conv_in(x)
        for level in self.down:
            for block in level.block:
                h = block(h)
            if hasattr(level, "downsample"):
                h = level.downsample(h)
        return self.conv_out(swish(self.norm_out(self.mid(h))))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        ch = CH * MULT[-1]
        self.conv_in = nn.Conv2d(Z, ch, 3, padding=1)
        self.mid = Mid(ch)
        self.up = nn.ModuleList([None] * len(MULT))
        for i in reversed(range(len(MULT))):
            level = nn.Module()
            level.block = nn.ModuleList()
            for _ in range(RES + 1):
                level.block.append(ResnetBlock(ch, CH * MULT[i]))
                ch = CH * MULT[i]
            if i != 0:
                level.upsample = Up(ch)
            self.up[i] = level
        self.norm_out = norm(ch)
        self.conv_out = nn.Conv2d(ch, 3, 3, padding=1)

    def forward(self, z):
        h = self.mid(self.conv_in(z))
        for i in reversed(range(len(MULT))):
            for block in self.up[i].block:
                h = block(h)
            if i != 0:
                h = self.up[i].upsample(h)
        return self.conv_out(swish(self.norm_out(h)))


class AutoencoderKL(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()
        self.quant_conv = nn.Conv2d(2 * Z, 2 * Z, 1)
        self.post_quant_conv = nn.Conv2d(Z, Z, 1)

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """Pixels (B, H, W, 3) in 0..1 to the latent mean (B, 4, H/8, W/8), unscaled."""
        x = pixels[:, : pixels.shape[1] // 8 * 8, : pixels.shape[2] // 8 * 8, :3].movedim(-1, 1) * 2.0 - 1.0
        moments = self.quant_conv(self.encoder(x))
        return moments[:, :Z]

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """Unscaled latent (B, 4, h, w) to pixels (B, 8h, 8w, 3) in 0..1."""
        x = self.decoder(self.post_quant_conv(latent))
        return torch.clamp((x + 1.0) / 2.0, min=0.0, max=1.0).movedim(1, -1)
