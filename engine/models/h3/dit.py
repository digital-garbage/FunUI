"""MiniMax H3 audio-video denoiser (DiT) and the H3 image denoiser, in plain torch.

Ported from ComfyUI (GPL-3.0), comfy/ldm/minimax/model.py. Module, parameter and buffer names are
the same as ComfyUI's, so a ComfyUI state dict loads with load_state_dict(strict=True).

A single-stream packed-token transformer denoises video (24 ch, patch 1x2x2) and stereo audio
(32 ch) latents together. The packed sequence is
  [text | cond rows | audio | video]       text-to-video, keyframes
  [text | reference blocks | audio | video] references
and for the image model [text | reference images | target image].

Timesteps: forward() takes the video sigma and derives per-token timesteps t = 1 - sigma itself.
The audio stream runs on its own shifted schedule (video shift 12, audio shift 3). A sampler that
carries the audio scaled onto the video schedule sets payload["audio_scale"]; forward() undoes the
scale and converts the velocity back.

Inputs of MiniMaxH3Model.forward (batch size is 1):
  video            [1, 24, T, H, W] video latent (normalized)
  audio            [1, 32, 2, A] audio latent, as the sampler carries it (see payload["audio_scale"])
  sigma            video sigma (float or tensor); the model's timestep is sigma * 1000
  text_states      [1, L, text_dim] text states, or [1, L, hidden] if preprocess_text_embeds() was run
  payload          optional dict, all keys optional:
      layout               PackedLayout (rebuilt when missing or when its shape signature differs)
      keyframes            list of {"resolved_frame_index", "latent" [1,24,t,h,w], "audio_latent" [1,32,2,a]}
      refs                 list of {"kind": image|audio|video|video_audio, "latent", "audio_latent",
                           "latent_t", "latent_h", "latent_w", "ref_audio_t"}
      cond_video_latents   condition latents in layout order (make_payload builds this from keyframes/refs)
      cond_audio_latents   same for audio
      visual_cond_noise_aug / audio_cond_noise_aug   condition strength, default 0.999 / 1.0
      text_token_tags      per text token modality tag (0 video, 1 text, 2 audio)
      seed                 seed of the condition noise augmentation
      audio_scale          the scale the sampler carries the audio at (1.0 = none)
  denoise_mask         [1, 1, T, H, W] token-grid mask, 1 = generate (see sampling.denoise_mask_values)
  audio_denoise_mask   [1, 1, 2, A] same for audio (one channel also broadcasts)
  sample_sigmas        the sampler's sigma schedule, only needed by PDD checkpoints
  sigma_shift_video / sigma_shift_audio   override the flow shifts
  block                list of hooks hook(index, x, inner); inner(x) runs DiT block `index` and the
                       first hook is the outermost wrapper
  attend               callable(q, k, v, info) replacing attention; q, k, v are [1, heads, S, head_dim] and the
                       result has the same shape; info has heads, head_dim, block_index, layout and attn
Returns [video_velocity, audio_velocity] (negated, as ComfyUI returns them; the sampler takes
x0 = x - out * sigma). The image model has no audio input and returns the video velocity only.
"""

import contextlib
import functools
import json
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sampling import (AUDIO_COND_TIMESTEP, FRAME_PER_TOKEN, FRAME_RESCALE, SHIFT_AUDIO, SHIFT_VIDEO,
                       VISUAL_COND_TIMESTEP, pdd_grid, time_shift_sigma)

__all__ = ["MiniMaxH3Model", "MiniMaxH3ImageModel", "PackedLayout", "config_from_state_dict", "make_payload"]


class Linear(nn.Linear):
    # weights come from the checkpoint, so skip the random init; they are cast to the input's
    # dtype at use, so they may stay as the file stores them (bf16 read straight from the file)
    def reset_parameters(self):
        return None

    def forward(self, x):
        bias = None if self.bias is None else self.bias.to(dtype=x.dtype)
        return F.linear(x, self.weight.to(dtype=x.dtype), bias)


class RMSNorm(nn.RMSNorm):
    def forward(self, x):
        weight = None if self.weight is None else self.weight.to(dtype=x.dtype)
        return F.rms_norm(x, self.normalized_shape, weight, self.eps)


def pad_to_patch_size(img, patch_size):
    # circular pad at the end of every patchified dim
    pad = ()
    for i in range(img.ndim - 2):
        pad = (0, (patch_size[i] - img.shape[i + 2] % patch_size[i]) % patch_size[i]) + pad
    return F.pad(img, pad, mode="circular")


def patchify_video(latent, patch_size=(1, 2, 2)):
    # [B, C, T, H, W] -> [B*t*h*w, C*pt*ph*pw]
    b, c, t_full, h_full, w_full = latent.shape
    pt, ph, pw = patch_size
    t, h, w = t_full // pt, h_full // ph, w_full // pw
    x = latent.reshape(b, c, t, pt, h, ph, w, pw)
    x = torch.einsum("nctrhpwq->nthwcrpq", x)
    return x.reshape(b * t * h * w, c * pt * ph * pw)


def unpatchify_video(rows, t, h, w, c=24, patch_size=(1, 2, 2)):
    pt, ph, pw = patch_size
    x = rows.reshape(-1, t, h, w, c, pt, ph, pw)
    x = torch.einsum("nthwcrpq->nctrhpwq", x)
    return x.reshape(-1, c, t * pt, h * ph, w * pw)


def pack_audio(latent):
    # [B, C=32, ch=2, T] -> [ch*T, 32] channel-major (ch0 t0..T-1, ch1 t0..T-1)
    b, c, ch, t = latent.shape
    return latent[0].permute(1, 2, 0).reshape(ch * t, c)


def unpack_audio(rows, ch=2):
    t = rows.shape[0] // ch
    return rows.reshape(ch, t, rows.shape[-1]).permute(2, 0, 1).unsqueeze(0)


def _axis_from_sqrt_area(dim, patch, sqrt_area):
    # linspace((1 - ratio) / 2, (1 + ratio) / 2, dim // patch, endpoint=False) * 32
    ratio = dim / sqrt_area
    n = dim // patch
    return (torch.arange(n, dtype=torch.float64) * (ratio / n) + (1.0 - ratio) / 2.0) * 32.0


def mask_row_values(mask, latent_t, lat_h, lat_w):
    # [T, H, W] denoise mask (1 = generate) -> per-2x2-patch-row float in [0, 1],
    # None when every row fully generates
    m = F.pad(mask, (0, lat_w - mask.shape[-1], 0, lat_h - mask.shape[-2]), mode="replicate")
    m = m.reshape(latent_t, lat_h // 2, 2, lat_w // 2, 2).amax(dim=(2, 4))
    values = m.reshape(-1)
    if bool((values >= 1.0 - 1e-3).all()):
        return None
    return values


def _frame_grid(h, w):
    # area-normalized (h, w) coordinates of one latent frame's 2x2-patch rows
    area = math.sqrt(h * w)
    hh, ww = torch.meshgrid(_axis_from_sqrt_area(h, 2, area), _axis_from_sqrt_area(w, 2, area), indexing="ij")
    return torch.stack([hh.reshape(-1), ww.reshape(-1)], dim=-1), _axis_from_sqrt_area(w, 2, area)


def _video_t_spans(n, phase=0):
    """Time spans of `n` latent frames; `phase` is the place in the block of 5 the first one has (a block cut after its first latent frame)."""
    return [FRAME_RESCALE * FRAME_PER_TOKEN[(k + phase) % 5] for k in range(n)]


def _video_t_grid(n, origin, phase=0):
    # origin + exclusive cumsum
    spans = torch.tensor(_video_t_spans(n, phase), dtype=torch.float64)
    return float(origin) + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])


def _ref_t_span(blk):
    # time-axis span a reference block occupies ahead of the target streams
    kind = blk["kind"]
    if kind == "image":
        return 1.0
    if kind == "audio":
        return float(blk["ref_audio_t"])
    if kind in ("video", "video_audio"):
        return max(float(blk["ref_audio_t"]), sum(_video_t_spans(blk["latent_t"])))
    return 0.0


def _audio_grid(cursor, t, w_low, w_high):
    # channel-major stereo rows: t advances per latent frame, w pinned to the grid extremes per stereo channel, h stays 0
    g = torch.zeros(t * 2, 3, dtype=torch.float64)
    g[:, 0] = (cursor + torch.arange(t, dtype=torch.float64)).repeat(2)
    g[:t, 2] = w_low
    g[t:, 2] = w_high
    return g


def _video_grid(vt, frame, cursor, phase=0):
    g = torch.empty(vt, frame.shape[0], 3, dtype=torch.float64)
    g[:, :, 0] = _video_t_grid(vt, cursor, phase)[:, None]
    g[:, :, 1:] = frame[None]
    return g.reshape(-1, 3)


def _coarse_video_grid(vt, full_t, frame, cursor):
    """Positions of `vt` latent frames that stand for `full_t` (C2S's coarse time scale): each sits where its cosine-basis sample lies on
    the full clip's timeline (sample k at full frame (k + 0.5) full_t / vt - 0.5), so the clip keeps its length and the sound its sync."""
    times = _video_t_grid(full_t, cursor)
    at = ((torch.arange(vt, dtype=torch.float64) + 0.5) * (full_t / vt) - 0.5).clamp(0, full_t - 1)
    lo = at.floor().long().clamp(max=full_t - 1)
    hi = (lo + 1).clamp(max=full_t - 1)
    t_rows = times[lo] + (times[hi] - times[lo]) * (at - lo.double())
    g = torch.empty(vt, frame.shape[0], 3, dtype=torch.float64)
    g[:, :, 0] = t_rows[:, None]
    g[:, :, 1:] = frame[None]
    return g.reshape(-1, 3)


class TimeEmbedder(nn.Module):
    def __init__(self, freq_dim, hidden, out, dtype=None, device=None):
        super().__init__()
        self.freq_dim = freq_dim
        self.proj_in = Linear(freq_dim, hidden, bias=True, dtype=dtype, device=device)
        self.proj_out = Linear(hidden, out, bias=True, dtype=dtype, device=device)

    def forward(self, t):
        # t: [M] in [0, 1]; fp32 throughout, cos before sin
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        args = t.to(torch.float32)[:, None] * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.proj_out(F.silu(self.proj_in(emb)))


def rope_rotation(angles, dtype):
    """[S, rot_dim] angles (duplicated halves) -> (cos, sin), each [1, S, 1, rot_dim/2] in dtype."""
    ang = angles[:, :angles.shape[-1] // 2]
    c, s = torch.cos(ang), torch.sin(ang)
    return c.reshape(1, -1, 1, c.shape[-1]).to(dtype), s.reshape(1, -1, 1, s.shape[-1]).to(dtype)


DIFFERENTIABLE = False      # set by `differentiable()` for a training step: the same numbers, but no tensor autograd keeps is written into


@contextlib.contextmanager
def differentiable():
    """Inside it the forward writes into nothing it has produced, so a backward pass can run through it (training)."""
    global DIFFERENTIABLE
    before, DIFFERENTIABLE = DIFFERENTIABLE, True
    try:
        yield
    finally:
        DIFFERENTIABLE = before


def _rms_rope(x, weight, eps, rope):
    # per-head RMSNorm over the full head dim, then split-half rope on the first 2*half dims:
    # (x1, x2) -> (x1 c - x2 s, x2 c + x1 s). x: [1, S, heads, head_dim]
    x = F.rms_norm(x, (x.shape[-1],), None if weight is None else weight.to(dtype=x.dtype), eps)
    c, s = rope
    half = c.shape[-1]
    rot = x[..., :2 * half]
    x1, x2 = rot[..., :half], rot[..., half:]
    if DIFFERENTIABLE:
        out1, out2 = x1 * c - x2 * s, x2 * c + x1 * s
    else:
        out1 = (x1 * c).addcmul_(x2, -s)
        out2 = (x2 * c).addcmul_(x1, s)
    return torch.cat((out1, out2, x[..., 2 * half:]), dim=-1)


class Attention(nn.Module):
    def __init__(self, hidden, heads, head_dim, eps, gate_compress=False, dtype=None, device=None):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        inner = heads * head_dim
        self.qkv_proj = Linear(hidden, inner * 3, bias=False, dtype=dtype, device=device)
        self.q_norm = RMSNorm(head_dim, eps=eps, dtype=dtype, device=device)
        self.k_norm = RMSNorm(head_dim, eps=eps, dtype=dtype, device=device)
        self.out_proj = Linear(inner, hidden, bias=False, dtype=dtype, device=device)
        self.to_gate_compress = None
        if gate_compress:
            # VSA gate: unused by the dense forward, only for sparse attention hooks (info["attn"])
            self.to_gate_compress = Linear(hidden, inner, bias=False, dtype=dtype, device=device)

    def forward(self, x, rope, attend=None, info=None):
        s = x.shape[0]
        q, k, v = self.qkv_proj(x).split(self.heads * self.head_dim, dim=-1)
        v = v.reshape(s, self.heads, self.head_dim)
        q = _rms_rope(q.reshape(1, s, self.heads, self.head_dim), self.q_norm.weight, self.q_norm.eps, rope)
        k = _rms_rope(k.reshape(1, s, self.heads, self.head_dim), self.k_norm.weight, self.k_norm.eps, rope)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(0, 1).unsqueeze(0)
        if attend is None:
            out = F.scaled_dot_product_attention(q, k, v)
        else:
            out = attend(q, k, v, dict(info or {}, attn=self, x=x))
        return self.out_proj(out.transpose(1, 2).reshape(s, self.heads * self.head_dim))


class RefinerAttention(Attention):
    # the token refiner has no rope: plain per-head RMSNorm on q and k
    def forward(self, x, rope=None, attend=None, info=None):
        s = x.shape[0]
        q, k, v = self.qkv_proj(x).split(self.heads * self.head_dim, dim=-1)
        q = self.q_norm(q.reshape(1, s, self.heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(k.reshape(1, s, self.heads, self.head_dim)).transpose(1, 2)
        v = v.reshape(1, s, self.heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.out_proj(out.transpose(1, 2).reshape(s, self.heads * self.head_dim))


class MLP(nn.Module):
    def __init__(self, hidden, ffn, dtype=None, device=None):
        super().__init__()
        self.fc1 = Linear(hidden, ffn * 2, bias=False, dtype=dtype, device=device)
        self.fc2 = Linear(ffn, hidden, bias=False, dtype=dtype, device=device)

    def forward(self, x):
        if not DIFFERENTIABLE and hasattr(self.fc2, "forward_swiglu") and not self.fc2._forward_hooks:        # an int8 layer takes the gate and up halves and folds the activation in; a LoRA hook on fc2 needs its real input, so then the plain steps run
            return self.fc2.forward_swiglu(self.fc1(x))
        gate, up = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(F.silu(gate) * up if DIFFERENTIABLE else F.silu(gate).mul_(up))


class AdalnProj(nn.Module):
    def __init__(self, t_dim, hidden, expand, modalities, apply_silu=True, dtype=None, device=None):
        super().__init__()
        self.expand = expand
        self.modalities = modalities
        self.hidden = hidden
        self.apply_silu = apply_silu
        self.linear = Linear(t_dim, expand * hidden * modalities, bias=True, dtype=dtype, device=device)

    def forward(self, t_emb):
        # [M, t_dim] -> expand tensors of [M*modalities, hidden]
        x = self.linear(F.silu(t_emb) if self.apply_silu else t_emb)
        x = x.view(x.shape[0] * self.modalities, self.expand * self.hidden)
        return x.chunk(self.expand, dim=-1)


# adaln modality tag per packed segment kind (text 1, visual 0, audio 2); mod rows are timestep * 3 + tag
SEG_TAG = {"text": 1, "video": 0, "audio": 2, "cond": 0, "ref_img": 0, "cond_audio": 2, "ref_audio": 2}


def _tag_runs(a, b, row_base, tags):
    # the presentation text span mixes tags (vision pads carry the video modality): one mod segment per tag run
    tags = tags.view(-1).tolist()
    runs = []
    run_start = 0
    for i in range(1, b - a + 1):
        if i == b - a or tags[i] != tags[run_start]:
            runs.append((a + run_start, a + i, row_base + int(tags[run_start])))
            run_start = i
    return runs


def _mod_row(vecs, row, dtype):
    # row is a mod-row index, or a per-token LongTensor of mod-row indices
    return vecs[row].to(dtype)


def _mod_scale_shift(h, shift, scale, segments):
    # segments: [(start, stop, mod_row)] covering h contiguously
    if DIFFERENTIABLE:
        parts = [h[a:b] * (1.0 + _mod_row(scale, row, h.dtype)) + _mod_row(shift, row, h.dtype) for a, b, row in segments]
        return parts[0] if len(parts) == 1 else torch.cat(parts)
    for a, b, row in segments:
        h[a:b].mul_(1.0 + _mod_row(scale, row, h.dtype)).add_(_mod_row(shift, row, h.dtype))
    return h


def _mod_gate(x, gate, other, segments):
    # accumulate the gated residual into the stream in place
    if DIFFERENTIABLE:
        parts = [x[a:b] + other[a:b] * _mod_row(gate, row, x.dtype) for a, b, row in segments]
        return parts[0] if len(parts) == 1 else torch.cat(parts)
    for a, b, row in segments:
        x[a:b].addcmul_(other[a:b], _mod_row(gate, row, x.dtype))
    return x


class RefinerBlock(nn.Module):
    def __init__(self, hidden, heads, head_dim, ffn, eps, qk_eps, dtype=None, device=None):
        super().__init__()
        self.norm1 = RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.norm2 = RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.attn = RefinerAttention(hidden, heads, head_dim, qk_eps, dtype=dtype, device=device)
        self.mlp = MLP(hidden, ffn, dtype=dtype, device=device)

    def forward(self, x):
        if DIFFERENTIABLE:
            x = self.attn(self.norm1(x)) + x
            return self.mlp(self.norm2(x)) + x
        x = self.attn(self.norm1(x)).add_(x)
        return self.mlp(self.norm2(x)).add_(x)


class TokenRefiner(nn.Module):
    def __init__(self, num_layers, hidden, heads, head_dim, ffn, eps, qk_eps, final_eps, dtype=None, device=None):
        super().__init__()
        self.blocks = nn.ModuleList([
            RefinerBlock(hidden, heads, head_dim, ffn, eps, qk_eps, dtype=dtype, device=device)
            for _ in range(num_layers)])
        self.final_norm = RMSNorm(hidden, eps=final_eps, dtype=dtype, device=device)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.final_norm(x)


class DiTBlock(nn.Module):
    def __init__(self, hidden, heads, head_dim, ffn, t_dim, eps, qk_eps,
                 apply_silu=True, adaln_dtype=None, gate_compress=False, dtype=None, device=None):
        super().__init__()
        self.norm1 = RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.norm2 = RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.attn = Attention(hidden, heads, head_dim, qk_eps, gate_compress=gate_compress, dtype=dtype, device=device)
        self.mlp = MLP(hidden, ffn, dtype=dtype, device=device)
        self.adaln_proj = AdalnProj(t_dim, hidden, 6, 3, apply_silu=apply_silu,
                                    dtype=adaln_dtype if adaln_dtype is not None else dtype, device=device)

    def forward(self, x, t_emb, mod_segments, rope, attend=None, info=None):
        # x is updated in place
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
        h = _mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments)
        x = _mod_gate(x, gate_msa, self.attn(h, rope, attend, info), mod_segments)
        h = _mod_scale_shift(self.norm2(x), shift_mlp, scale_mlp, mod_segments)
        return _mod_gate(x, gate_mlp, self.mlp(h), mod_segments)


class FinalLayer(nn.Module):
    def __init__(self, hidden, t_dim, video_dim, audio_dim, eps, apply_silu=True, adaln_dtype=None, pdd_steps=1,
                 dtype=None, device=None):
        super().__init__()
        self.video_dim = video_dim
        self.norm = RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.adaln_proj = AdalnProj(t_dim, hidden, 2, 1, apply_silu=apply_silu,
                                    dtype=adaln_dtype if adaln_dtype is not None else dtype, device=device)
        # output heads are the checkpoint's fp32 island; norm/adaln are stored at model dtype.
        # a PDD checkpoint ships pdd_steps stacked heads per stream
        self.video_out = Linear(hidden, video_dim * pdd_steps, bias=True, dtype=torch.float32, device=device)
        self.audio_out = None
        if audio_dim is not None:
            self.audio_out = Linear(hidden, audio_dim * pdd_steps, bias=True, dtype=torch.float32, device=device)

    @property
    def pdd_steps(self):
        return self.video_out.weight.shape[0] // self.video_dim

    def _modulate(self, x, shift, scale, seg):
        # seg: (start, stop, row) of a target stream, where row is a mod-row index or a per-token index tensor
        a, b, row = seg
        return (self.norm(x[a:b]) * (1.0 + _mod_row(scale, row, scale.dtype)) + _mod_row(shift, row, shift.dtype)).to(torch.float32)

    def forward(self, x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids):
        # grids: one decreasing sigma grid (pdd_steps + 1 points) per output stream, video first
        shift, scale = self.adaln_proj(t_emb)
        n = self.pdd_steps
        if n > 1:
            # a step consumes the heads of the grid intervals it spans
            if sample_sigmas is None:
                raise ValueError("MiniMax H3 PDD heads need the sampler's sigma schedule")
            i = int((sample_sigmas - sigma).abs().argmin())
            sigma_next = sample_sigmas[min(i + 1, sample_sigmas.shape[0] - 1)]
            start, stop = (min(range(n + 1), key=lambda k: abs(grids[0][k] - float(s))) for s in (sigma, sigma_next))
            start = min(start, n - 1)
            stop = max(stop, start + 1)
        out = []
        for head, seg, grid in zip((self.video_out, self.audio_out), (video_seg, audio_seg), grids):
            h = self._modulate(x, shift, scale, seg)
            out.append(head(h) if n == 1 else _pdd_head(head, h, grid, start, stop))
        return out


def _pdd_head(head, h, grid, start, stop):
    # PDD head bank: row block 0 is a full head, later blocks are offsets from it;
    # the step from grid[start] to grid[stop] takes the dt-weighted mean of the heads it spans
    dt = [grid[k] - grid[k + 1] for k in range(start, stop)]
    w = torch.tensor(dt, dtype=h.dtype, device=h.device) / sum(dt)
    weight, bias = head.weight.to(h.dtype), head.bias.to(h.dtype)
    rows = weight.reshape(len(grid) - 1, -1, weight.shape[1])
    brows = bias.reshape(len(grid) - 1, -1)
    first = max(start, 1)
    return F.linear(h, rows[0] + torch.einsum("n,noi->oi", w[first - start:], rows[first:stop]),
                    brows[0] + torch.einsum("n,no->o", w[first - start:], brows[first:stop]))


def _keep_of(blk, n):
    """The block's codec-pruning mask as a flat bool vector over its `n` rows (token frame, row, column), or None when every row stays."""
    keep = blk.get("keep")
    if keep is None:
        return None
    keep = torch.as_tensor(keep).reshape(-1).bool().cpu()
    if keep.numel() != n:
        raise ValueError(f"the codec pruning mask of a reference has {keep.numel()} tokens, its picture has {n}")
    return None if bool(keep.all()) else keep


class PackedLayout:
    """Static packed-sequence structure for one shape/conditioning signature."""

    def __init__(self, text_len, latent_t, latent_h, latent_w, audio_t, keyframes=None, refs=None, shift=0, full_t=None):
        frame, w_grid = _frame_grid(latent_h, latent_w)
        frame_rows = frame.shape[0]

        segments = [("text", text_len)]  # (kind, n_rows)
        g = torch.zeros(text_len, 3, dtype=torch.float64)
        g[:, 0] = torch.arange(text_len, dtype=torch.float64)
        pos = [g]  # per segment: [n, 3] float64 (t, h, w)

        img_pos, img_update = [], []
        audio_pos, audio_update = [torch.zeros(0, dtype=torch.long)], [torch.zeros(0, dtype=torch.bool)]
        row = text_len
        self.cond_frames = []          # (first row, end row, the pixel frame it starts at, latent frames) of each picture block a keyframe brought

        target_audio_w = (float(w_grid[0]), float(w_grid[-1]))
        # refs pack between text and the targets, so the target timeline starts after their spans
        cursor = float(text_len)
        for blk in refs or ():
            cursor += _ref_t_span(blk)

        if keyframes:
            # keyframe cond rows right after text, sharing the target spatial grid;
            # anchors count from the target timeline origin, FRAME_RESCALE per pixel frame, 1.0 per audio latent frame
            for kf in keyframes:
                cond_t = cursor + FRAME_RESCALE * kf["resolved_frame_index"]
                video_latent = kf.get("latent")
                if video_latent is not None:
                    vt = video_latent.shape[2]
                    n = vt * frame_rows
                    segments.append(("cond", n))
                    self.cond_frames.append((row, row + n, int(kf["resolved_frame_index"]), vt))
                    pos.append(_video_grid(vt, frame, cond_t, int(kf.get("phase", 0))))
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                audio_latent = kf.get("audio_latent")
                if audio_latent is not None:
                    rt = audio_latent.shape[-1]
                    segments.append(("cond_audio", rt * 2))
                    pos.append(_audio_grid(cond_t, rt, *target_audio_w))
                    audio_pos.append(torch.arange(row, row + rt * 2))
                    audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                    row += rt * 2

        self.ref_start = self.ref_end = row    # the rows of the references: the CodecOPSD LoRA acts on these only
        if refs:
            cursor = float(text_len)
            for blk in refs:
                kind = blk["kind"]
                if kind == "image":
                    r_frame, _ = _frame_grid(blk["latent_h"], blk["latent_w"])
                    n = r_frame.shape[0]
                    g = torch.empty(n, 3, dtype=torch.float64)
                    g[:, 0] = cursor
                    g[:, 1:] = r_frame
                    keep = _keep_of(blk, n)
                    if keep is not None:               # codec pruning: the dropped rows are left out, the kept ones keep their places
                        g, n = g[keep], int(keep.sum())
                    segments.append(("ref_img", n))
                    pos.append(g)
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                    cursor += 1.0
                elif kind == "audio":
                    rt = blk["ref_audio_t"]
                    if rt > 0:
                        segments.append(("ref_audio", rt * 2))
                        pos.append(_audio_grid(cursor, rt, *target_audio_w))
                        audio_pos.append(torch.arange(row, row + rt * 2))
                        audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                        row += rt * 2
                    cursor += float(rt)
                elif kind in ("video", "video_audio"):
                    # the block's audio rows pack immediately before its video rows, both sharing the cursor origin
                    rt = blk["ref_audio_t"]
                    vt = blk["latent_t"]
                    r_frame, r_w_grid = _frame_grid(blk["latent_h"], blk["latent_w"])
                    if rt > 0:
                        segments.append(("ref_audio", rt * 2))
                        pos.append(_audio_grid(cursor, rt, float(r_w_grid[0]), float(r_w_grid[-1])))
                        audio_pos.append(torch.arange(row, row + rt * 2))
                        audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                        row += rt * 2
                    n = vt * r_frame.shape[0]
                    grid = _video_grid(vt, r_frame, cursor)
                    keep = _keep_of(blk, n)
                    if keep is not None:
                        grid, n = grid[keep], int(keep.sum())
                    segments.append(("ref_img", n))
                    pos.append(grid)
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                    cursor += max(float(rt), sum(_video_t_spans(vt)))

        self.ref_end = row
        # target audio (none for the image model) then target video, always last; `shift` pixel frames later on the timeline when a
        # streamed chunk is placed after the finished ones (Mix Forcing), which then sit at keyframe indices from 0 up to it
        cursor += FRAME_RESCALE * float(shift)
        if audio_t:
            segments.append(("audio", audio_t * 2))
            pos.append(_audio_grid(cursor, audio_t, *target_audio_w))
            audio_pos.append(torch.arange(row, row + audio_t * 2))
            audio_update.append(torch.ones(audio_t * 2, dtype=torch.bool))
            row += audio_t * 2

        n_video = latent_t * frame_rows
        segments.append(("video", n_video))
        pos.append(_video_grid(latent_t, frame, cursor) if not full_t or full_t == latent_t else _coarse_video_grid(latent_t, full_t, frame, cursor))
        img_pos.append(torch.arange(row, row + n_video))
        img_update.append(torch.ones(n_video, dtype=torch.bool))
        row += n_video

        self.seq_len = row
        self.position_ids = torch.cat(pos)  # [S, 3] float64
        self.img_pos = torch.cat(img_pos)
        self.img_update = torch.cat(img_update)
        self.audio_pos = torch.cat(audio_pos)
        self.audio_update = torch.cat(audio_update)
        self.signature = (text_len, latent_t, latent_h, latent_w, audio_t)
        self.full_t = full_t if full_t and full_t != latent_t else None     # C2S's coarse time: these frames stand for a longer clip
        # contiguous segment table (start, stop, kind)
        # kinds: text / cond / cond_audio / ref_img / ref_audio / audio / video
        seg_abs = []
        off = 0
        for kind, n in segments:
            seg_abs.append((off, off + n, kind))
            off += n
        self.segments = seg_abs


def make_payload(keyframes=None, refs=None, text_token_tags=None, seed=0, audio_scale=1.0,
                 visual_cond_noise_aug=None, audio_cond_noise_aug=None):
    """Build the payload dict the DiT takes (what ComfyUI's MiniMaxH3.extra_conds builds, without the layout)."""
    # a pinned picture is laid on the grid of the clip: an odd side is filled up the way the clip's own is
    keyframes = [k if k.get("latent") is None else {**k, "latent": pad_to_patch_size(k["latent"], (1, 2, 2))} for k in keyframes or []]
    refs_ = refs or []
    payload = {}
    if text_token_tags is not None:
        payload["text_token_tags"] = text_token_tags
    if keyframes:
        payload["keyframes"] = keyframes
    if refs:
        payload["refs"] = refs
    # condition latents in packed-layout order: keyframes, then references
    payload["cond_video_latents"] = [kf["latent"] for kf in keyframes if kf.get("latent") is not None] + [r["latent"] for r in refs_ if "latent" in r]
    kept = [None for kf in keyframes if kf.get("latent") is not None] + [r.get("keep") for r in refs_ if "latent" in r]
    if any(k is not None for k in kept):
        payload["cond_video_keep"] = kept                  # codec pruning: which rows of each condition stay
    payload["cond_audio_latents"] = [kf["audio_latent"] for kf in keyframes if kf.get("audio_latent") is not None] + [r["audio_latent"] for r in refs_ if r.get("audio_latent") is not None]
    if visual_cond_noise_aug is not None:
        payload["visual_cond_noise_aug"] = visual_cond_noise_aug
    if audio_cond_noise_aug is not None:
        payload["audio_cond_noise_aug"] = audio_cond_noise_aug
    payload["seed"] = seed
    payload["audio_scale"] = audio_scale
    return payload


def _as_scalar(sigma, device):
    return torch.as_tensor(sigma, device=device).flatten()[0]


class MiniMaxH3Model(nn.Module):
    cancel_check = None                                   # a callable that raises when the run is stopped; called between two blocks
    probes = None                                         # one record per shape the model ran at: where the first call at it spent its time (the run reads and clears it)
    _probe_sig = None
    _probe_now = None
    cards = None                                          # a cards.Cards: the blocks run on several cards at once (None: one card)

    def __init__(self, hidden_size=5376, num_layers=50, token_refiner_num_layers=2,
                 num_attention_heads=56, attention_head_dim=128, ffn_hidden_size=14336,
                 latents_dim=24, audio_latents_dim=32, patch_size=(1, 2, 2), text_dim=5120,
                 timestep_input_dim=256, time_embed_hidden_size=5376, time_embed_dim=2688,
                 rope_inv_freq_len=16, norm_eps=1e-5, qk_norm_eps=1e-5, final_norm_eps=1e-5,
                 sigma_shift_video=SHIFT_VIDEO, sigma_shift_audio=SHIFT_AUDIO,
                 adaln_curve_grid=None, adaln_affine_dim=None, gate_compress=False, pdd_steps=1,
                 image_model=None, dtype=None, device=None, **kwargs):
        super().__init__()
        self.dtype = dtype
        self.hidden_size = hidden_size
        self.patch_size = tuple(patch_size)
        self.latents_dim = latents_dim
        self.audio_latents_dim = audio_latents_dim
        self.sigma_shift_video = sigma_shift_video
        self.sigma_shift_audio = sigma_shift_audio
        self.use_adaln_curves = adaln_curve_grid is not None
        # curve-form checkpoints replace the time embedder and full-width adaln weights with a small shared basis of the time-embedding curve
        curve = {"apply_silu": not self.use_adaln_curves,
                 "adaln_dtype": torch.float32 if self.use_adaln_curves else dtype}
        video_patch_dim = latents_dim * self.patch_size[0] * self.patch_size[1] * self.patch_size[2]

        self.video_patch_proj = Linear(video_patch_dim, hidden_size, bias=True, dtype=torch.float32, device=device)
        if audio_latents_dim is not None:
            self.audio_patch_proj = Linear(audio_latents_dim, hidden_size, bias=True, dtype=torch.float32, device=device)
        self.condition_proj = Linear(text_dim, hidden_size, bias=True, dtype=dtype, device=device)
        if self.use_adaln_curves:
            self.register_buffer("adaln_t_table", torch.empty(adaln_curve_grid, time_embed_dim, dtype=torch.float32, device=device))
            if adaln_affine_dim:
                # the curve's affine map back to the full time embedding (coordinates c -> mean + c @ basis). The forward pass does not use it: it is
                # what a LoRA written for the full-width adaln layers is projected through. Some files carry it inside the model file.
                self.register_buffer("adaln_basis", torch.empty(time_embed_dim, adaln_affine_dim, dtype=torch.float32, device=device))
                self.register_buffer("adaln_mean", torch.empty(adaln_affine_dim, dtype=torch.float32, device=device))
        else:
            self.time_embedder = TimeEmbedder(timestep_input_dim, time_embed_hidden_size, time_embed_dim,
                                              dtype=torch.float32, device=device)
        self.rope = nn.Module()
        self.rope.register_buffer("inv_freq", torch.empty(rope_inv_freq_len, dtype=torch.float32, device=device))
        self.token_refiner = TokenRefiner(token_refiner_num_layers, hidden_size, num_attention_heads,
                                          attention_head_dim, ffn_hidden_size, norm_eps, qk_norm_eps,
                                          final_norm_eps, dtype=dtype, device=device)
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_attention_heads, attention_head_dim, ffn_hidden_size,
                     time_embed_dim, norm_eps, qk_norm_eps, **curve, gate_compress=gate_compress,
                     dtype=dtype, device=device)
            for _ in range(num_layers)])
        self.final_layer = FinalLayer(hidden_size, time_embed_dim, video_patch_dim, audio_latents_dim,
                                      final_norm_eps, **curve, pdd_steps=pdd_steps, dtype=dtype, device=device)

    def preprocess_text_embeds(self, text_states):
        """[B, L, text_dim] text states -> [B, L, hidden] refined text embeds. Run once per prompt."""
        if text_states.shape[-1] == self.hidden_size:
            return text_states
        return self.token_refiner(self.condition_proj(text_states[0])).unsqueeze(0)

    def rope_freqs(self, position_ids, device):
        # [S, 3] float64 -> [S, 6 * rope_inv_freq_len] fp32
        pos = position_ids.to(torch.float32).to(device)
        inv = self.rope.inv_freq.to(device)
        per_axis = pos.unsqueeze(-1) * inv.view(1, 1, -1)      # [S, 3, n]
        t_f, h_f, w_f = per_axis.unbind(dim=1)
        half = torch.cat((t_f, h_f, w_f), dim=-1)
        return torch.cat((half, half), dim=-1)

    def _cond_rows(self, latents, pack, aug, seed, device, keeps=None):
        # condition latents -> rows, with condition noise augmentation (every condition restarts the same RNG stream);
        # `keeps`: per latent a bool mask of the rows that stay (codec pruning), applied after the noise so the kept rows get the noise they would have had
        rows = []
        for i, z in enumerate(latents):
            r = pack(z.to(torch.float32))
            if aug < 1.0:
                gen = torch.Generator("cpu").manual_seed(seed)
                noise = torch.randn(r.shape, generator=gen, dtype=torch.float32)
                r = aug * r + (1.0 - aug) * noise.to(r.device)
            keep = keeps[i] if keeps and i < len(keeps) else None
            if keep is not None:
                r = r[torch.as_tensor(keep).reshape(-1).bool().to(r.device)]
            rows.append(r.to(device))
        return torch.cat(rows, dim=0) if rows else None

    def _embed_and_pack(self, video_x, audio_x, text_states, layout, payload):
        device = video_x.device
        dtype = text_states.dtype
        img_update = layout.img_update.to(device)
        audio_update = layout.audio_update.to(device)
        video_rows = patchify_video(video_x.to(torch.float32), self.patch_size)
        cond_video_rows = self._cond_rows(
            payload.get("cond_video_latents", []), lambda z: patchify_video(z, self.patch_size),
            payload.get("visual_cond_noise_aug", VISUAL_COND_TIMESTEP), int(payload.get("seed", 0)), device, keeps=payload.get("cond_video_keep"))

        all_video_rows = video_rows
        if cond_video_rows is not None:
            all_video_rows = torch.empty(img_update.shape[0], video_rows.shape[1], dtype=torch.float32, device=device)
            all_video_rows[~img_update] = cond_video_rows
            all_video_rows[img_update] = video_rows
        video_embed = self.video_patch_proj(all_video_rows).to(dtype)

        if audio_x is not None:
            audio_rows = pack_audio(audio_x.to(torch.float32))
            cond_audio_rows = self._cond_rows(
                payload.get("cond_audio_latents", []), pack_audio,
                payload.get("audio_cond_noise_aug", AUDIO_COND_TIMESTEP), int(payload.get("seed", 0)) + 1, device)
            all_audio_rows = audio_rows
            if cond_audio_rows is not None:
                all_audio_rows = torch.empty(audio_update.shape[0], audio_rows.shape[1], dtype=torch.float32, device=device)
                all_audio_rows[~audio_update] = cond_audio_rows
                all_audio_rows[audio_update] = audio_rows
            audio_embed = self.audio_patch_proj(all_audio_rows).to(dtype)
        text_states = text_states[0]
        if text_states.shape[-1] != self.hidden_size:
            text_states = self.token_refiner(self.condition_proj(text_states))

        # segments are contiguous: assemble by slices, embed rows follow segment order
        h = torch.empty(layout.seq_len, self.hidden_size, dtype=dtype, device=device)
        voff = aoff = 0
        for a, b, kind in layout.segments:
            n = b - a
            if kind == "text":
                h[a:b] = text_states
            elif kind in ("cond", "ref_img", "video"):
                h[a:b] = video_embed[voff:voff + n]
                voff += n
            else:  # ref_audio / audio
                h[a:b] = audio_embed[aoff:aoff + n]
                aoff += n
        return h

    def _time_embedding(self, unique_t, device, dtype):
        t_vals = torch.tensor(unique_t, dtype=torch.float32, device=device)
        if self.use_adaln_curves:
            # adaln projections consume interpolated coordinates of the time-embedding curve
            table = self.adaln_t_table.to(device, torch.float32)   # float32, as ComfyUI keeps it
            pos = t_vals.clamp(0.0, 1.0) * (table.shape[0] - 1)     # t in [0,1] -> fractional grid index
            i0 = pos.floor().long().clamp(max=table.shape[0] - 2)   # keeps t=1.0 on the last interval
            return torch.lerp(table[i0], table[i0 + 1], (pos - i0).unsqueeze(1))
        return self.time_embedder(t_vals).to(dtype)

    @staticmethod
    def _probe_clock(device):
        """The time after the card has finished what was queued (only asked for on the first call at a shape)."""
        if getattr(device, "type", "") == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    def _run_blocks(self, h, t_emb, mod_segments, layout, block=None, attend=None, motion_block=None):
        rope = rope_rotation(self.rope_freqs(layout.position_ids, h.device), h.dtype)
        if self.cards is not None and not block:           # a block hook works on the whole stream inside a block, so it keeps to one card
            done = self.cards.run(self, h, t_emb, mod_segments, rope, attend, {"layout": layout, "rope": rope, "motion_block": motion_block}, self.cancel_check)
            if done is not None:
                return done
        probe, stamps = self._probe_now, []
        for i, blk in enumerate(self.blocks):
            if probe is not None:
                stamps.append(self._probe_clock(h.device))
            if self.cancel_check is not None:
                self.cancel_check()                           # a hard Stop ends the step here, between two blocks, not at the end of the step
            if motion_block is not None:
                motion_block(i, h, layout)
            info = {"heads": blk.attn.heads, "head_dim": blk.attn.head_dim, "block_index": i, "layout": layout, "rope": rope}
            if block:                                         # a block hook that rebuilds the block itself (Shadow negative) needs what the block was given
                self.block_state = {"t_emb": t_emb, "mod_segments": mod_segments, "rope": rope, "attend": attend, "info": info, "layout": layout}
            if not block:
                h = blk(h, t_emb, mod_segments, rope, attend, info)
                continue
            # hooks may call inner more than once, so it works on a copy
            fn = lambda x, blk=blk, info=info: blk(x.clone(), t_emb, mod_segments, rope, attend, info)
            for hook in reversed(block):
                fn = functools.partial(lambda hook, inner, x, i=i: hook(i, x, inner), hook, fn)
            h = fn(h)
        if probe is not None:
            stamps.append(self._probe_clock(h.device))
            probe["blocks"] = [b - a for a, b in zip(stamps, stamps[1:])]
        return h

    def forward(self, video, audio, sigma, text_states, payload=None, denoise_mask=None, audio_denoise_mask=None,
                sample_sigmas=None, sigma_shift_video=None, sigma_shift_audio=None, block=None, attend=None):
        payload = payload or {}
        shift_v = float(self.sigma_shift_video if sigma_shift_video is None else sigma_shift_video)
        shift_a = float(self.sigma_shift_audio if sigma_shift_audio is None else sigma_shift_audio)
        sigma_v = _as_scalar(sigma, video.device).float().clamp(min=1e-6)

        # the sampler carries the audio as (sigma_v / sigma_a) * x_audio; undo it so the network sees
        # the stream's own latent and velocity
        scale = float(payload.get("audio_scale", 1.0))
        audio_src = audio
        if scale != 1.0:
            sigma_a = time_shift_sigma(sigma_v, shift_v, shift_a)
            carry = (sigma_a / sigma_v).to(audio_src.dtype)
            audio = audio_src * carry

        out = self._forward(video, audio, sigma_v, text_states, payload, denoise_mask, audio_denoise_mask,
                            sample_sigmas, shift_v, shift_a, block, attend)

        # Masked rows predict at mask * sigma; scale their velocity to match the outer x0 conversion.
        if denoise_mask is not None:
            out[0] = out[0] * denoise_mask
        if audio_denoise_mask is not None:
            out[1] = out[1] * audio_denoise_mask

        if scale != 1.0:
            # d/d(sigma_v) of the carried variable
            out[1] = ((1.0 - scale) * (audio_src * carry)
                      + (1.0 + (scale - 1.0) * sigma_a).to(out[1].dtype) * out[1])
        return out

    def _forward(self, video_x, audio_x, sigma_v, text_states, payload, denoise_mask, audio_denoise_mask,
                 sample_sigmas, shift_v, shift_a, block, attend):
        orig_t, orig_h, orig_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
        video_x = pad_to_patch_size(video_x, self.patch_size)
        if video_x.shape[0] != 1:
            raise ValueError("MiniMax H3 supports batch size 1")
        device = video_x.device

        latent_t, lat_h, lat_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
        audio_t = audio_x.shape[-1]
        text_len = text_states.shape[1]
        layout = payload.get("layout")
        built = 0.0
        full_t = payload.get("full_t")                     # C2S: fewer latent frames standing for the whole clip
        full_t = full_t if full_t and full_t != latent_t else None
        if layout is None or layout.signature != (text_len, latent_t, lat_h, lat_w, audio_t) or getattr(layout, "full_t", None) != full_t:
            began = time.perf_counter()
            layout = PackedLayout(text_len, latent_t, lat_h, lat_w, audio_t,
                                  keyframes=payload.get("keyframes"), refs=payload.get("refs"), shift=payload.get("target_shift", 0), full_t=full_t)
            built = time.perf_counter() - began
            payload["layout"] = layout                     # kept for the next call, and for hooks that need to know which rows are the picture
        probing = self._probe_sig != layout.signature      # the first call at a shape: where its time goes is kept in `probes` (shape-specific set-up shows there)
        if probing:
            if self.probes is None:
                self.probes = []
            self._probe_sig = layout.signature
            self._probe_now = {"signature": layout.signature, "rows": layout.seq_len, "layout": built, "embed": 0.0, "blocks": []}
            self.probes.append(self._probe_now)
        else:
            self._probe_now = None
        holder = getattr(self, "ref_rows", None)
        if holder is not None:                             # the CodecOPSD LoRA acts on the reference rows only
            holder.start, holder.end = layout.ref_start, layout.ref_end
        self.layout_now = layout                           # the rows of the call that is running, for layer hooks that treat parts of the stream alike (SparkStreamer's roles)

        t_v = float(1.0 - sigma_v)
        t_a = float(1.0 - time_shift_sigma(sigma_v, shift_v, shift_a))

        # distinct timesteps are known analytically: text/pad follow video, cond rows pin near 1
        vis_aug = float(payload.get("visual_cond_noise_aug", VISUAL_COND_TIMESTEP))
        aud_aug = float(payload.get("audio_cond_noise_aug", AUDIO_COND_TIMESTEP))
        seg_t = {"text": t_v, "video": t_v, "audio": t_a,
                 "cond": max(t_v, vis_aug), "ref_img": max(t_v, vis_aug),
                 "cond_audio": max(t_a, aud_aug), "ref_audio": max(t_a, aud_aug)}
        if payload.get("fix_t"):                           # Mix Forcing's timing: text and finished chunks clean, the reference picture just under
            seg_t.update(text=1.0, cond=1.0, cond_audio=1.0, ref_img=vis_aug, ref_audio=1.0)

        # masked rows run at their own strength: mask value m puts a row at sigma = m * sigma_stream,
        # so its label is 1 - m * sigma, clamped at the cond timestep for fully preserved rows
        t_pin_v = max(t_v, VISUAL_COND_TIMESTEP)
        t_pin_a = max(t_a, AUDIO_COND_TIMESTEP)
        video_rows_t = None
        audio_rows_t = None
        if denoise_mask is not None:
            m = mask_row_values(denoise_mask[0, 0].to(torch.float32), latent_t, lat_h, lat_w)
            if m is not None:
                rows_t = (1.0 - m * sigma_v.to(m.device)).clamp(max=t_pin_v)
                if rows_t.unique().numel() == 1:
                    seg_t["video"] = float(rows_t[0])
                else:
                    video_rows_t = rows_t
        if audio_denoise_mask is not None:
            # Audio tokens are packed channel-first. A shared mask must label both stereo streams.
            m = audio_denoise_mask[0, 0].expand(audio_x.shape[-2:]).to(torch.float32).reshape(-1)
            if not bool((m >= 1.0 - 1e-3).all()):
                sigma_a = 1.0 - t_a
                rows_t = (1.0 - m * sigma_a).clamp(max=t_pin_a)
                if rows_t.unique().numel() == 1:
                    seg_t["audio"] = float(rows_t[0])
                else:
                    audio_rows_t = rows_t

        unique_t = sorted({t_v, t_a} | {seg_t[k] for _, _, k in layout.segments}
                          | (set(video_rows_t.unique().tolist()) if video_rows_t is not None else set())
                          | (set(audio_rows_t.unique().tolist()) if audio_rows_t is not None else set()))
        t_row = {t: i for i, t in enumerate(unique_t)}

        def rows_to_mod_index(rows_t, tag):
            # per-row timestep values -> per-row mod-row indices into the t_emb table
            levels = rows_t.unique()
            base = torch.tensor([t_row[v] * 3 + tag for v in levels.tolist()],
                                dtype=torch.long, device=rows_t.device)
            return base[torch.searchsorted(levels, rows_t)]

        text_tags = payload.get("text_token_tags")
        mod_segments = []
        for a, b, kind in layout.segments:
            row_base = t_row[seg_t[kind]] * 3
            if kind == "text" and text_tags is not None:
                mod_segments.extend(_tag_runs(a, b, row_base, text_tags))
            elif kind == "video" and video_rows_t is not None:
                mod_segments.append((a, b, rows_to_mod_index(video_rows_t, SEG_TAG[kind])))
            elif kind == "audio" and audio_rows_t is not None:
                mod_segments.append((a, b, rows_to_mod_index(audio_rows_t, SEG_TAG[kind])))
            else:
                mod_segments.append((a, b, row_base + SEG_TAG[kind]))

        began = self._probe_clock(device)
        h = self._embed_and_pack(video_x, audio_x, text_states, layout, payload)
        t_emb = self._time_embedding(unique_t, device, text_states.dtype)
        if self._probe_now is not None:
            self._probe_now["embed"] = self._probe_clock(device) - began
        h = self._run_blocks(h, t_emb, mod_segments, layout, block, attend, payload.get("motion_block"))

        # target streams are single contiguous segments (audio then video, last two)
        va, vb, _ = next(s for s in layout.segments if s[2] == "video")
        aa, ab, _ = next(s for s in layout.segments if s[2] == "audio")
        if video_rows_t is not None:
            video_seg = (va, vb, rows_to_mod_index(video_rows_t, 0) // 3)
        else:
            video_seg = (va, vb, t_row[seg_t["video"]])
        if audio_rows_t is not None:
            audio_seg = (aa, ab, rows_to_mod_index(audio_rows_t, 0) // 3)
        else:
            audio_seg = (aa, ab, t_row[seg_t["audio"]])
        grids = (pdd_grid(self.final_layer.pdd_steps, shift_v), pdd_grid(self.final_layer.pdd_steps, shift_a))
        if sample_sigmas is not None:
            sample_sigmas = torch.as_tensor(sample_sigmas, dtype=torch.float32)
        v, a = self.final_layer(h, t_emb, video_seg, audio_seg, sigma_v, sample_sigmas, grids)

        video_out = unpatchify_video(v, latent_t, lat_h // 2, lat_w // 2, self.latents_dim, self.patch_size)
        video_out = video_out[:, :, :orig_t, :orig_h, :orig_w]
        audio_out = unpack_audio(a)

        return [-video_out.to(video_x.dtype), -audio_out.to(audio_x.dtype)]


class MiniMaxH3ImageModel(MiniMaxH3Model):
    """MiniMax-H3-Image: the H3 DiT without the audio stream, denoising one latent frame.

    Packed sequence [text | reference images | target image]. The checkpoint's PDD head bank is distilled on
    its own sigma grid (pdd_sigmas) instead of the video models' shifted uniform grid.
    """

    def __init__(self, pdd_sigmas, pdd_steps=1, **kwargs):
        super().__init__(audio_latents_dim=None, pdd_steps=pdd_steps, **kwargs)
        self.pdd_sigmas = [float(s) for s in pdd_sigmas]

    def forward(self, video, sigma, text_states, payload=None, sample_sigmas=None, block=None, attend=None):
        """video [1, 24, 1, H, W], sigma (float or tensor), text_states; payload keys as above (no audio ones)."""
        orig_h, orig_w = video.shape[3], video.shape[4]
        x = pad_to_patch_size(video, self.patch_size)
        if x.shape[0] != 1:
            raise ValueError("MiniMax H3 supports batch size 1")
        payload = payload or {}
        device = x.device

        latent_t, lat_h, lat_w = x.shape[2], x.shape[3], x.shape[4]
        text_len = text_states.shape[1]
        layout = payload.get("layout")
        if layout is None or layout.signature != (text_len, latent_t, lat_h, lat_w, 0):
            layout = PackedLayout(text_len, latent_t, lat_h, lat_w, 0, refs=payload.get("refs"))

        # text follows the target, reference rows pin near 1
        sigma = float(_as_scalar(sigma, device))
        t = 1.0 - sigma
        seg_t = {"text": t, "video": t, "ref_img": max(t, VISUAL_COND_TIMESTEP)}
        unique_t = sorted({seg_t[k] for _, _, k in layout.segments})
        t_row = {v: i for i, v in enumerate(unique_t)}

        text_tags = payload.get("text_token_tags")
        mod_segments = []
        for a, b, kind in layout.segments:
            row_base = t_row[seg_t[kind]] * 3
            if kind == "text" and text_tags is not None:
                mod_segments.extend(_tag_runs(a, b, row_base, text_tags))
            else:
                mod_segments.append((a, b, row_base + SEG_TAG[kind]))

        h = self._embed_and_pack(x, None, text_states, layout, payload)
        t_emb = self._time_embedding(unique_t, device, text_states.dtype)
        h = self._run_blocks(h, t_emb, mod_segments, layout, block, attend)

        va, vb, _ = layout.segments[-1]  # the target image is the last segment
        if sample_sigmas is not None:
            sample_sigmas = torch.as_tensor(sample_sigmas, dtype=torch.float32)
        v, = self.final_layer(h, t_emb, (va, vb, t_row[t]), None, sigma, sample_sigmas, (self.pdd_sigmas,))
        out = unpatchify_video(v, latent_t, lat_h // 2, lat_w // 2, self.latents_dim, self.patch_size)
        return -out[:, :, :, :orig_h, :orig_w].to(x.dtype)


def _count_blocks(keys, prefix):
    count = 0
    while any(k.startswith(prefix.format(count)) for k in keys):
        count += 1
    return count


def dropped_blocks(metadata) -> list:
    """Which blocks of the full model a shorter one was made without, as its file says (H3-Tiny); [] for a full model."""
    try:
        said = json.loads((metadata or {}).get("h3tiny") or "{}").get("dropped_blocks")
        return sorted({int(n) for n in said or []})
    except (ValueError, TypeError, AttributeError):
        return []


def key_prefix_of(names) -> str:
    """What stands in front of the denoiser's tensor names: nothing, or what ComfyUI and some merge tools put there when they save."""
    from backend.gguf_weights import STRIP
    return next((p for p in STRIP if p + "video_patch_proj.weight" in names), "")


def config_from_state_dict(state_dict, metadata=None, key_prefix=""):
    """Constructor kwargs from a state dict (tensors or plain shape tuples) and the safetensors metadata.

    Mirrors ComfyUI's model_detection for MiniMax H3. Returns None when the keys are not an H3 checkpoint.
    "image_model" is "minimax_h3" (audio-video) or "minimax_h3_image"; use MiniMaxH3Model or
    MiniMaxH3ImageModel accordingly. Pass dtype and device yourself.
    """
    keys = set(state_dict.keys())

    def shape(name):
        v = state_dict[key_prefix + name]
        dims = tuple(v.shape if hasattr(v, "shape") else v)
        if name.endswith(".weight") and key_prefix + name + "_s_rel" in keys:          # 3 to 6 bits a value: the stored row is shorter than the layer is wide
            from backend.quant import packed_width, read_tag
            tag = state_dict.get(key_prefix + name.removesuffix(".weight") + ".comfy_quant")
            rel = state_dict[key_prefix + name + "_s_rel"]
            return (dims[0], packed_width(rel.shape if hasattr(rel, "shape") else rel, read_tag(tag) if isinstance(tag, torch.Tensor) and not tag.is_meta else {}))
        return dims

    if key_prefix + "video_patch_proj.weight" not in keys or key_prefix + "condition_proj.weight" not in keys:
        return None
    cfg = {}
    audio = key_prefix + "audio_patch_proj.weight" in keys  # the image checkpoints have no audio stream
    cfg["image_model"] = "minimax_h3" if audio else "minimax_h3_image"
    cfg["num_layers"] = _count_blocks(keys, key_prefix + "blocks.{}.")
    cfg["token_refiner_num_layers"] = _count_blocks(keys, key_prefix + "token_refiner.blocks.{}.")
    cfg["hidden_size"] = shape("video_patch_proj.weight")[0]
    # a PDD checkpoint stacks pdd_steps output heads per stream (declared in its config metadata)
    pdd_steps = 1
    if metadata is not None and "config" in metadata:
        pdd_steps = json.loads(metadata["config"]).get("transformer", {}).get("pdd_steps", 1)
    cfg["latents_dim"] = shape("final_layer.video_out.weight")[0] // (4 * pdd_steps)  # patch 1x2x2
    if audio:
        cfg["audio_latents_dim"] = shape("final_layer.audio_out.weight")[0] // pdd_steps
    cfg["attention_head_dim"] = shape("blocks.0.attn.q_norm.weight")[0]
    cfg["num_attention_heads"] = shape("blocks.0.attn.qkv_proj.weight")[0] // (3 * cfg["attention_head_dim"])
    cfg["ffn_hidden_size"] = shape("blocks.0.mlp.fc1.weight")[0] // 2
    cfg["text_dim"] = shape("condition_proj.weight")[1]
    if key_prefix + "adaln_t_table" in keys:
        # adaln over a precomputed curve basis (no time embedder)
        grid, k = shape("adaln_t_table")
        cfg["adaln_curve_grid"] = grid
        cfg["time_embed_dim"] = k
        if key_prefix + "adaln_basis" in keys and key_prefix + "adaln_mean" in keys:
            cfg["adaln_affine_dim"] = shape("adaln_basis")[1]
    else:
        cfg["timestep_input_dim"] = shape("time_embedder.proj_in.weight")[1]
        cfg["time_embed_hidden_size"] = shape("time_embedder.proj_in.weight")[0]
        cfg["time_embed_dim"] = shape("time_embedder.proj_out.weight")[0]
    cfg["rope_inv_freq_len"] = shape("rope.inv_freq")[0]
    cfg["gate_compress"] = key_prefix + "blocks.0.attn.to_gate_compress.weight" in keys  # VSA-trained
    if metadata is not None and "config" in metadata:
        cfg.update(json.loads(metadata["config"]).get("transformer", {}))
    return cfg
