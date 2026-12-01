"""DWD ("Decoding Without a Decoder"): the video's pixels come from the denoiser's last step, with no video VAE decode.

At the last step the final hidden states of the video rows go through the adapter's pixel head: a full-rank expansion onto the
Sol-H3 decoder's token grid, then its last layers, final norm and pixel projection. Ported from ComfyUI-piFlow (Copyright (c) 2026
Hansheng Chen, Apache-2.0); see the NOTICE.
"""

import torch
import torch.nn.functional as F
from torch import nn

from engine.models.h3.vae import Linear, NonCausalViT3DDecoder, _rms_norm, rms_rope_split_half

PATCH, PATCH_T, OUT_CH = 16, 4, 3
FRAMES_TO_TRIM = 3                      # frames dropped from the first latent of every native block
PIXEL_PATCH_SIZE = (32, 32)             # one H3 video token is 1x2x2 latents of the 16x VAE: 32x32 pixels per latent frame
# affine RGB colour codec of Sol's ImageNet-normalised RGB output -> [-1, 1]
COLOR_MEAN = (-0.03, -0.088, -0.188)
COLOR_STD = (0.458, 0.448, 0.45)


class SolHead(NonCausalViT3DDecoder):
    """The pixel refiner: the last Sol-H3-VAE decoder layers with a linear expansion in place of the latent embedding. The first
    latent of every native block has its own one-frame projection."""

    def __init__(self, in_channels, pixel_patch_size, num_layers):
        super().__init__(num_layers=num_layers)
        del self.x_embedder
        self.expansion = (pixel_patch_size[0] // PATCH, pixel_patch_size[1] // PATCH)
        self.feature_expand = Linear(in_channels, self.dim * self.expansion[0] * self.expansion[1])
        self.first_frame_proj_out = Linear(self.dim, OUT_CH * (PATCH_T - FRAMES_TO_TRIM) * PATCH * PATCH)

    @classmethod
    def from_state_dict(cls, sd, in_channels, pixel_patch_size):
        return cls(in_channels, pixel_patch_size, 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks.")))

    def expand(self, features, token_grid_size):
        """(1, t * h * w, in_channels) features on a (t, h, w) token grid -> the Sol tokens in block-major rows, with the geometry tables."""
        t, h, w = token_grid_size
        e_h, e_w = self.expansion
        T, H, W = t, h * e_h, w * e_w
        D, S = self.dim, self.num_global
        geo = self._build_geometry(T, H, W)
        rows = geo["rows"]
        x = torch.empty(rows[-1][1], D, dtype=features.dtype, device=features.device)
        frames = features[0].view(t, h * w, -1)
        for b, (r0, r1) in enumerate(rows):
            f = frames[b * self.block:(b + 1) * self.block]
            x[r0:r1 - S] = self.feature_expand(f).view(-1, h, w, e_h, e_w, D).permute(0, 1, 3, 2, 4, 5).reshape(-1, D)
        x[geo["glob"].to(x.device)] = torch.cat([self.register_tokens[0].to(dtype=x.dtype, device=x.device), x.new_zeros(1, D)], 0).repeat(len(rows), 1)
        return x, geo, (T, H, W)

    def refine(self, x, geo, latent_shape):
        """Expanded tokens -> pixels in [-1, 1], (1, F, 3, 16H, 16W), refined layer by layer over the native blocks."""
        T, H, W = latent_shape
        heads, dh, D, S, R = self.heads, self.dim_head, self.dim, self.num_global, self.ring
        dev = x.device
        rows, slot_rows = geo["rows"], geo["slot_rows"]
        gslot = geo["gslot"].to(dev)
        shifts = [(sh["ids"].to(dev), [[(qi.to(dev), ki.to(dev)) for qi, ki in wins] for wins in sh["windows_at"]], sh["blocks_at"]) for sh in geo["shifts"]]
        q, k, v = (torch.empty(R * slot_rows, heads, dh, dtype=x.dtype, device=dev) for _ in range(3))
        attn_out = torch.empty(R * slot_rows, D, dtype=x.dtype, device=dev)
        for li, blk in enumerate(self.blocks):
            attn, (ids, windows_at, blocks_at) = blk.attn, shifts[li % 2]
            for b, (r0, r1) in enumerate(rows):
                s0 = (b % R) * slot_rows
                s1 = s0 + r1 - r0
                qkv = attn.to_qkv(_rms_norm(x[r0:r1], blk.norm1))
                qq, kk, vv = qkv.view(1, r1 - r0, heads, 3 * dh).chunk(3, -1)
                qq, kk = rms_rope_split_half(qq, kk, self.pos_embed(ids[None, r0:r1].to(x.dtype)), attn.eps)
                q[s0:s1], k[s0:s1], v[s0:s1] = qq[0], kk[0], vv[0]
                for qi, ki in windows_at[b]:
                    attn_out[qi] = attn.attention(*(t.transpose(1, 2) for t in (q[qi], k[ki], v[ki])))
                gs = gslot[b]
                attn_out[gs] = F.scaled_dot_product_attention(
                    *(t[None].transpose(1, 2) for t in (q[gs], k[s0:s1], v[s0:s1]))).transpose(1, 2).reshape(1, S, -1)[0]
                for c in blocks_at[b]:
                    c0, c1 = rows[c]
                    cs = (c % R) * slot_rows
                    x[c0:c1] = blk.post_attention(attn_out[cs:cs + c1 - c0], x[c0:c1])
        del q, k, v, attn_out, shifts
        first_t = PATCH_T - FRAMES_TO_TRIM
        num_frames = sum(first_t + ((r1 - r0 - S) // (H * W) - 1) * PATCH_T for r0, r1 in rows)
        pixels = torch.empty(num_frames, OUT_CH, H * PATCH, W * PATCH, device="cpu", dtype=torch.float32)
        f0 = 0
        for r0, r1 in rows:
            n = (r1 - r0 - S) // (H * W)
            y = self.norm_out(x[r0:r1 - S]).view(n, H, W, D)
            out = [self.first_frame_proj_out(y[:1]).view(H, W, OUT_CH, first_t, PATCH, PATCH).permute(3, 2, 0, 4, 1, 5).reshape(first_t, OUT_CH, H * PATCH, W * PATCH)]
            if n > 1:
                out.append(self.proj_out(y[1:]).view(n - 1, H, W, OUT_CH, PATCH_T, PATCH, PATCH).permute(0, 4, 3, 1, 5, 2, 6).reshape((n - 1) * PATCH_T, OUT_CH, H * PATCH, W * PATCH))
            out = torch.cat(out).float().cpu()
            pixels[f0:f0 + out.shape[0]].copy_(out)
            f0 += out.shape[0]
        mean = torch.tensor(COLOR_MEAN).view(-1, 1, 1)
        std = torch.tensor(COLOR_STD).view(-1, 1, 1)
        return pixels.mul_(std).add_(mean).clamp_(-1, 1)[None]


class NormOut(nn.Module):
    """The DWD output norm: an affine-free LayerNorm modulated by (scale, shift) = linear(silu(t_emb))."""

    def __init__(self, hidden, t_dim, eps):
        super().__init__()
        self.eps = eps
        self.linear = Linear(t_dim, 2 * hidden)

    def forward(self, x, t_emb, row):
        scale, shift = self.linear(F.silu(t_emb)).to(x.dtype).chunk(2, dim=-1)
        return F.layer_norm(x, x.shape[-1:], eps=self.eps).mul_(1 + scale[row]).add_(shift[row])


class Head(nn.Module):
    """The norm and the pixel refiner of a DWD adapter, built from its tensors."""

    def __init__(self, sd, eps):
        super().__init__()
        hidden, t_dim = sd["dwd_norm_out.linear.weight"].shape
        hidden //= 2
        refiner = {k[len("dwd_pixel_refiner."):]: v for k, v in sd.items() if k.startswith("dwd_pixel_refiner.")}
        if "register_tokens" not in refiner:
            raise ValueError("this DWD adapter has a pixel refiner this port does not know")
        self.dwd_norm_out = NormOut(hidden, t_dim, eps)
        self.dwd_pixel_refiner = SolHead.from_state_dict(refiner, refiner["feature_expand.weight"].shape[1], PIXEL_PATCH_SIZE)

    def load(self, sd):
        missing, unexpected = self.load_state_dict(sd, strict=False, assign=True)
        if missing or unexpected:
            raise ValueError(f"the DWD tensors do not match the pixel head: missing {missing[:4]}, unexpected {unexpected[:4]}")
        return self

    def decode(self, h, t_emb, mod_segments, layout):
        """The (F, H, W, 3) pixels in 0..1 of the final hidden states h."""
        _, latent_t, latent_h, latent_w, _ = layout.signature
        va, vb, _ = next(s for s in layout.segments if s[2] == "video")
        row = next(r for a, b, r in mod_segments if (a, b) == (va, vb)) // 3          # block mod rows are timestep * 3 + tag
        features = self.dwd_norm_out(h[va:vb], t_emb, row)[None]
        expanded = self.dwd_pixel_refiner.expand(features, (latent_t, latent_h // 2, latent_w // 2))
        del features
        pixels = self.dwd_pixel_refiner.refine(*expanded)[0]
        return pixels.add_(1).mul_(0.5).permute(0, 2, 3, 1)
