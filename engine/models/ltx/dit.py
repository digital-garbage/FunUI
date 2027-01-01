"""LTX audio-video denoiser (LTX 2.3 and 2.5), in plain torch.

Ported from ComfyUI (GPL-3.0), comfy/ldm/lightricks (av_model.py, model.py, embeddings_connector.py). Module and parameter
names are the same as ComfyUI's, so a checkpoint's denoiser loads with load_state_dict(strict=True).

Two streams run side by side through every block: video tokens (one per latent pixel) and audio tokens (one per latent
frame). Each attends to itself and to its half of the text, then the two read each other.

Inputs of LTXAVModel.forward:
  video              [B, 128, F, H, W] video latent
  audio              [B, 8, T, 16] audio latent
  sigma              the noise level, float or a tensor of one value
  context            [B, L, video_width + audio_width] from preprocess_text_embeds()
  frame_rate         frames per second of the clip
  denoise_mask       [B, 1, F, H, W], 1 = generate, 0 = keep (a start picture); None generates everything
  audio_denoise_mask [B, 1, T, 1] the same for the audio
  guides             [(latent [1, 128, 1, H, W], pixel frame, looseness)]: pictures the video passes through, looseness 0 = exactly
  block              hooks hook(index, (vx, ax), inner); inner((vx, ax)) runs block `index`, the first hook is outermost
  attend             callable(q, k, v, info) replacing attention; q, k, v are [B, heads, S, head_dim]
Returns [video_velocity, audio_velocity]; the clean latent is x - velocity * sigma.
"""

import json
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["LTXAVModel", "config_from_state_dict"]

AUDIO_HOP, AUDIO_SAMPLE_RATE, AUDIO_DOWNSAMPLE = 160, 16000, 4        # how an audio latent frame maps to seconds


class Linear(nn.Linear):
    # weights come from the file: skip the random init, and cast them to the input's dtype at use (they may stay bf16)
    def reset_parameters(self):
        return None

    def forward(self, x):
        bias = None if self.bias is None else self.bias.to(device=x.device, dtype=x.dtype)
        return F.linear(x, self.weight.to(device=x.device, dtype=x.dtype), bias)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps, affine=True, dtype=None, device=None):
        super().__init__()
        self.eps = eps
        if affine:
            self.weight = nn.Parameter(torch.empty(dim, dtype=dtype, device=device))
        else:
            self.register_parameter("weight", None)

    def forward(self, x):
        weight = None if self.weight is None else self.weight.to(device=x.device, dtype=x.dtype)
        return F.rms_norm(x, (x.shape[-1],), weight, self.eps)


def _norm(x):
    return F.rms_norm(x, (x.shape[-1],), eps=1e-6)


def _table(table, like):
    return table.to(device=like.device, dtype=like.dtype)


class Modulation:
    """Timestep embeddings of one stream: `data` [B, U, n*dim] and, when tokens differ in noise level, `index` [tokens]
    saying which of the U rows each token uses (one row per distinct level, not per token, to save memory)."""

    def __init__(self, data, index=None):
        self.data, self.index = data, index

    def values(self, table, part):
        """The `part` slice of the block's table plus the embedding: a tuple of [B, tokens or 1, dim]."""
        n = table.shape[0]
        rows = self.data.reshape(*self.data.shape[:2], n, -1)[:, :, part]
        out = (_table(table[part], rows)[None, None] + rows).unbind(dim=2)
        if self.index is None:
            return out
        return tuple(v.index_select(1, self.index.to(v.device)) for v in out)


# --- positions ----------------------------------------------------------------------------------

def _freq_grid(axes, dim, double, device):
    count = dim // (2 * axes)
    if double:
        steps = np.linspace(0.0, 1.0, count, dtype=np.float64)
        return torch.tensor(np.power(10000.0, steps) * math.pi / 2, dtype=torch.float32, device=device)
    return 10000.0 ** torch.linspace(0.0, 1.0, count, device=device, dtype=torch.float32) * math.pi / 2


def rope_matrix(positions, max_pos, dim, heads, split, double, dtype):
    """Rotation matrices [B, tokens, heads, head_dim/2, 2, 2] for positions [B, axes, tokens]."""
    axes = positions.shape[1]
    grid = _freq_grid(axes, dim, double, positions.device)
    frac = torch.stack([positions[:, i] / max_pos[i] for i in range(axes)], dim=-1)
    freqs = (grid * (frac.unsqueeze(-1) * 2 - 1)).transpose(-1, -2).flatten(2)
    cos, sin = freqs.cos().to(dtype), freqs.sin().to(dtype)
    pad = (dim // 2 - freqs.shape[-1]) if split else (dim % (2 * axes)) // 2
    if pad:
        cos = torch.cat((torch.ones_like(cos[:, :, :pad]), cos), dim=-1)
        sin = torch.cat((torch.zeros_like(sin[:, :, :pad]), sin), dim=-1)
    b, t, half = cos.shape
    cos, sin = cos.reshape(b, t, heads, half // heads), sin.reshape(b, t, heads, half // heads)
    matrix = torch.stack((cos, -sin, sin, cos), dim=-1)
    return matrix.reshape(b, t, heads, half // heads, 2, 2), split


def rotate(x, pe):
    """Turn each pair of x [B, tokens, width] by pe. Split layout pairs a head's first half with its second half."""
    matrix, split = pe
    heads = matrix.shape[2]
    t = x.reshape(x.shape[0], x.shape[1], heads, -1)
    t = t.reshape(*t.shape[:-1], 2, -1).movedim(-2, -1) if split else t.reshape(*t.shape[:-1], -1, 2)
    matrix = matrix.to(device=t.device, dtype=t.dtype)
    first, second = t[..., 0], t[..., 1]
    out = torch.stack((matrix[..., 0, 0] * first + matrix[..., 0, 1] * second,
                       matrix[..., 1, 0] * first + matrix[..., 1, 1] * second), dim=-2 if split else -1)
    return out.reshape(x.shape)


def video_coords(frames, height, width, scale, causal, device):
    """[1, 3, tokens, 2]: where each video token starts and ends, in pixels (time in frames)."""
    start = torch.stack(torch.meshgrid(torch.arange(frames, device=device), torch.arange(height, device=device),
                                       torch.arange(width, device=device), indexing="ij"), dim=0).reshape(3, -1)
    coords = torch.stack((start, start + 1), dim=-1) * torch.tensor(scale, device=device)[:, None, None]
    if causal:                                                  # the first latent frame covers one pixel frame
        coords[0] = (coords[0] + 1 - scale[0]).clamp(min=0)
    return coords[None]


def guide_coords(height, width, frame, scale, device):
    """[1, 3, tokens, 2]: where the tokens of one picture pinned at a pixel frame start and end. It lasts that one frame."""
    coords = video_coords(1, height, width, scale, True, device)
    coords[:, 0] += frame
    return coords


def audio_coords(frames, device):
    """[1, 1, tokens, 2]: where each audio token starts and ends, in seconds."""
    def at(first):
        mel = torch.arange(first, first + frames, dtype=torch.float32, device=device) * AUDIO_DOWNSAMPLE
        return (mel + 1 - AUDIO_DOWNSAMPLE).clip(min=0) * AUDIO_HOP / AUDIO_SAMPLE_RATE
    return torch.stack((at(0), at(1)), dim=-1)[None, None]


# --- layers -------------------------------------------------------------------------------------

def timestep_features(t, dim=256):
    half = dim // 2
    exponent = -math.log(10000) * torch.arange(half, dtype=torch.float32, device=t.device) / half
    emb = t[:, None].float() * torch.exp(exponent)[None, :]
    return torch.cat([torch.cos(emb), torch.sin(emb)], dim=-1)


class TimestepEmbedding(nn.Module):
    def __init__(self, dim, **kw):
        super().__init__()
        self.linear_1 = Linear(256, dim, **kw)
        self.linear_2 = Linear(dim, dim, **kw)

    def forward(self, x):
        return self.linear_2(F.silu(self.linear_1(x)))


class CombinedTimestep(nn.Module):
    def __init__(self, dim, **kw):
        super().__init__()
        self.timestep_embedder = TimestepEmbedding(dim, **kw)


class AdaLayerNormSingle(nn.Module):
    def __init__(self, dim, coefficient, **kw):
        super().__init__()
        self.emb = CombinedTimestep(dim, **kw)
        self.linear = Linear(dim, coefficient * dim, **kw)

    def forward(self, t, dtype):
        """t [N] -> (modulation [N, coefficient*dim], embedding [N, dim])."""
        embedded = self.emb.timestep_embedder(timestep_features(t).to(dtype))
        return self.linear(F.silu(embedded)), embedded


class GELU(nn.Module):
    def __init__(self, dim_in, dim_out, bias=True, **kw):
        super().__init__()
        self.proj = Linear(dim_in, dim_out, bias=bias, **kw)

    def forward(self, x):
        return F.gelu(self.proj(x), approximate="tanh")


class FeedForward(nn.Module):
    def __init__(self, dim, bias=True, **kw):
        super().__init__()
        self.net = nn.Sequential(GELU(dim, dim * 4, bias=bias, **kw), nn.Identity(), Linear(dim * 4, dim, bias=bias, **kw))

    def forward(self, x):
        return self.net(x)


def sdpa(q, k, v, info=None):
    return F.scaled_dot_product_attention(q, k, v, attn_mask=None)


class Attention(nn.Module):
    def __init__(self, query_dim, context_dim, heads, head_dim, gated=False, **kw):
        super().__init__()
        inner = heads * head_dim
        context_dim = query_dim if context_dim is None else context_dim
        self.heads, self.head_dim = heads, head_dim
        self.q_norm = RMSNorm(inner, 1e-5, **kw)
        self.k_norm = RMSNorm(inner, 1e-5, **kw)
        self.to_q = Linear(query_dim, inner, **kw)
        self.to_k = Linear(context_dim, inner, **kw)
        self.to_v = Linear(context_dim, inner, **kw)
        self.to_gate_logits = Linear(query_dim, heads, **kw) if gated else None
        self.to_out = nn.Sequential(Linear(inner, query_dim, **kw))

    def forward(self, x, context=None, pe=None, k_pe=None, attend=sdpa, info=None):
        context = x if context is None else context
        q = self.q_norm(self.to_q(x))
        k = self.k_norm(self.to_k(context))
        v = self.to_v(context)
        if pe is not None:                                      # the norms span all heads, the rotation is per head
            q = rotate(q, pe)
            k = rotate(k, pe if k_pe is None else k_pe)
        q, k, v = (t.reshape(t.shape[0], t.shape[1], self.heads, self.head_dim).transpose(1, 2) for t in (q, k, v))
        out = attend(q, k, v, dict(info or {}, heads=self.heads, head_dim=self.head_dim)).transpose(1, 2)
        if self.to_gate_logits is not None:
            out = out * (2.0 * torch.sigmoid(self.to_gate_logits(x))).unsqueeze(-1).to(out.dtype)
        return self.to_out(out.reshape(out.shape[0], out.shape[1], -1))


class ConnectorBlock(nn.Module):
    def __init__(self, dim, heads, head_dim, gated, **kw):
        super().__init__()
        self.attn1 = Attention(dim, None, heads, head_dim, gated=gated, **kw)
        self.ff = FeedForward(dim, **kw)

    def forward(self, x, pe):
        x = x + self.attn1(_norm(x), pe=pe)
        return x + self.ff(_norm(x))


class Connector(nn.Module):
    """A small transformer over the text states that fills the sequence up with learned registers."""

    def __init__(self, heads, head_dim, layers, split, gated, registers=128, max_pos=4096, **kw):
        super().__init__()
        dim = heads * head_dim
        self.dim, self.heads, self.split, self.max_pos = dim, heads, split, max_pos
        self.transformer_1d_blocks = nn.ModuleList([ConnectorBlock(dim, heads, head_dim, gated, **kw) for _ in range(layers)])
        self.num_learnable_registers = registers
        self.learnable_registers = nn.Parameter(torch.empty(registers, dim, **kw))

    def forward(self, x):
        copies = math.ceil(max(1024, x.shape[1]) / self.num_learnable_registers)
        registers = torch.tile(self.learnable_registers.to(x), (copies, 1))
        x = torch.cat((x, registers[x.shape[1]:].unsqueeze(0).expand(x.shape[0], -1, -1)), dim=1)
        positions = torch.arange(x.shape[1], dtype=torch.float32, device=x.device)[None, None]
        pe = rope_matrix(positions, [self.max_pos], self.dim, self.heads, self.split, True, x.dtype)
        for block in self.transformer_1d_blocks:
            x = block(x, pe)
        return _norm(x)


class SingleProjection(nn.Module):
    def __init__(self, in_dim, dim, **kw):
        super().__init__()
        self.in_dim, self.dim = in_dim, dim
        self.linear_1 = Linear(in_dim, dim, **kw)

    def forward(self, x):
        return self.linear_1(F.rms_norm(x, (x.shape[-1],), eps=1e-6) * (self.dim / self.in_dim) ** 0.5)


class Block(nn.Module):
    def __init__(self, v_dim, a_dim, heads, a_heads, head_dim, a_head_dim, gated, cross_adaln, ff_bias, audio_ff_bias, **kw):
        super().__init__()
        self.cross_adaln = cross_adaln
        self.attn1 = Attention(v_dim, None, heads, head_dim, gated=gated, **kw)
        self.audio_attn1 = Attention(a_dim, None, a_heads, a_head_dim, gated=gated, **kw)
        self.attn2 = Attention(v_dim, v_dim, heads, head_dim, gated=gated, **kw)
        self.audio_attn2 = Attention(a_dim, a_dim, a_heads, a_head_dim, gated=gated, **kw)
        self.audio_to_video_attn = Attention(v_dim, a_dim, a_heads, a_head_dim, gated=gated, **kw)
        self.video_to_audio_attn = Attention(a_dim, v_dim, a_heads, a_head_dim, gated=gated, **kw)
        self.ff = FeedForward(v_dim, bias=ff_bias, **kw)
        self.audio_ff = FeedForward(a_dim, bias=audio_ff_bias, **kw)
        n = 9 if cross_adaln else 6
        self.scale_shift_table = nn.Parameter(torch.empty(n, v_dim, **kw))
        self.audio_scale_shift_table = nn.Parameter(torch.empty(n, a_dim, **kw))
        if cross_adaln:
            self.prompt_scale_shift_table = nn.Parameter(torch.empty(2, v_dim, **kw))
            self.audio_prompt_scale_shift_table = nn.Parameter(torch.empty(2, a_dim, **kw))
        self.scale_shift_table_a2v_ca_audio = nn.Parameter(torch.empty(5, a_dim, **kw))
        self.scale_shift_table_a2v_ca_video = nn.Parameter(torch.empty(5, v_dim, **kw))

    def _text(self, x, context, attn, table, prompt_table, mod, prompt, attend, info):
        if not self.cross_adaln:
            return attn(_norm(x), context=context, attend=attend, info=info)
        shift, scale, gate = mod.values(table, slice(6, 9))
        kv = _table(prompt_table, x)[None, None]
        if prompt is not None:
            kv = kv + prompt.reshape(x.shape[0], prompt.shape[1], 2, -1)
        kv_shift, kv_scale = kv.unbind(dim=2)
        return attn(_norm(x) * (1 + scale) + shift, context=context * (1 + kv_scale) + kv_shift, attend=attend, info=info) * gate

    def _stream(self, x, context, attn1, attn2, table, prompt_table, mod, prompt, pe, attend, info, kind):
        shift, scale = mod.values(table, slice(0, 2))
        out = attn1(_norm(x) * (1 + scale) + shift, pe=pe, attend=attend, info=dict(info, kind=kind + "_self"))
        x = x + out * mod.values(table, slice(2, 3))[0]
        return x + self._text(x, context, attn2, table, prompt_table, mod, prompt, attend, dict(info, kind=kind + "_text"))

    def _feed(self, x, ff, table, mod):
        shift, scale = mod.values(table, slice(3, 5))
        return x + ff(_norm(x) * (1 + scale) + shift) * mod.values(table, slice(5, 6))[0]

    def forward(self, x, c, attend=sdpa, info=None):
        """x = (video, audio) tokens; c holds the run's text, modulations and positions. Never changes x in place."""
        vx, ax = x
        info = info or {}
        vx = self._stream(vx, c["v_context"], self.attn1, self.attn2, self.scale_shift_table,
                          getattr(self, "prompt_scale_shift_table", None), c["v_mod"], c["v_prompt"], c["v_pe"], attend, info, "video")
        ax = self._stream(ax, c["a_context"], self.audio_attn1, self.audio_attn2, self.audio_scale_shift_table,
                          getattr(self, "audio_prompt_scale_shift_table", None), c["a_mod"], c["a_prompt"], c["a_pe"], attend, info, "audio")

        a_norm, v_norm = _norm(ax), _norm(vx)                 # the audio as it was before the two read each other
        video, audio = self.scale_shift_table_a2v_ca_video, self.scale_shift_table_a2v_ca_audio
        a_scale_av, a_shift_av, a_scale_va, a_shift_va = c["a_cross"].values(audio[:4], slice(None))
        v_scale_av, v_shift_av, v_scale_va, v_shift_va = c["v_cross"].values(video[:4], slice(None))
        heard = self.audio_to_video_attn(v_norm * (1 + v_scale_av) + v_shift_av, context=a_norm * (1 + a_scale_av) + a_shift_av,
                                         pe=c["v_cross_pe"], k_pe=c["a_cross_pe"], attend=attend, info=dict(info, kind="audio_to_video"))
        new_vx = vx + heard * c["v_gate"].values(video[4:], slice(None))[0]
        v_norm = _norm(new_vx)                                # the audio listens to the video that has already heard it
        seen = self.video_to_audio_attn(a_norm * (1 + a_scale_va) + a_shift_va, context=v_norm * (1 + v_scale_va) + v_shift_va,
                                        pe=c["a_cross_pe"], k_pe=c["v_cross_pe"], attend=attend, info=dict(info, kind="video_to_audio"))
        ax = ax + seen * c["a_gate"].values(audio[4:], slice(None))[0]

        vx = self._feed(new_vx, self.ff, self.scale_shift_table, c["v_mod"])
        ax = self._feed(ax, self.audio_ff, self.audio_scale_shift_table, c["a_mod"])
        return vx, ax


# --- the model ----------------------------------------------------------------------------------

class LTXAVModel(nn.Module):
    def __init__(self, in_channels=128, audio_in_channels=128, cross_attention_dim=4096, audio_cross_attention_dim=2048,
                 attention_head_dim=128, audio_attention_head_dim=64, num_attention_heads=32, audio_num_attention_heads=32,
                 caption_channels=3840, num_layers=48, positional_embedding_max_pos=(20, 2048, 2048),
                 audio_positional_embedding_max_pos=(20,), causal_temporal_positioning=False, vae_scale_factors=(8, 32, 32),
                 use_middle_indices_grid=False, timestep_scale_multiplier=1000.0, av_ca_timestep_scale_multiplier=1.0,
                 apply_gated_attention=False, caption_proj_before_connector=True, caption_projection_first_linear=True,
                 cross_attention_adaln=False, ff_bias=True, audio_ff_bias=True, use_prompt_adaln_single=True,
                 use_keyframes_abs_pos_embedding=False, rope_type=None, frequencies_precision="float32",
                 connector_attention_head_dim=128, connector_num_attention_heads=30, connector_num_layers=2,
                 audio_connector_attention_head_dim=None, audio_connector_num_attention_heads=None,
                 connector_apply_gated_attention=False, dtype=None, device=None, **unused):
        super().__init__()
        kw = {"dtype": dtype, "device": device}
        dim, a_dim = num_attention_heads * attention_head_dim, audio_num_attention_heads * audio_attention_head_dim
        self.inner_dim, self.audio_inner_dim = dim, a_dim
        self.heads, self.audio_heads = num_attention_heads, audio_num_attention_heads
        self.cross_attention_dim, self.audio_cross_attention_dim = cross_attention_dim, audio_cross_attention_dim
        self.caption_channels = caption_channels
        self.max_pos, self.audio_max_pos = list(positional_embedding_max_pos), list(audio_positional_embedding_max_pos)
        self.causal, self.scale, self.middle = causal_temporal_positioning, tuple(vae_scale_factors), use_middle_indices_grid
        self.time_scale, self.av_time_scale = timestep_scale_multiplier, av_ca_timestep_scale_multiplier
        self.split = rope_type == "split"
        self.double = frequencies_precision == "float64"

        self.patchify_proj = Linear(in_channels, dim, **kw)
        self.audio_patchify_proj = Linear(audio_in_channels, a_dim, **kw)
        if use_keyframes_abs_pos_embedding:
            self.keyframes_abs_pos_embedding = nn.Parameter(torch.empty(1, dim, **kw))
        else:
            self.keyframes_abs_pos_embedding = None
        n = 9 if cross_attention_adaln else 6
        self.adaln_single = AdaLayerNormSingle(dim, n, **kw)
        self.audio_adaln_single = AdaLayerNormSingle(a_dim, n, **kw)
        prompted = cross_attention_adaln and use_prompt_adaln_single
        self.prompt_adaln_single = AdaLayerNormSingle(dim, 2, **kw) if prompted else None
        self.audio_prompt_adaln_single = AdaLayerNormSingle(a_dim, 2, **kw) if prompted else None
        self.av_ca_video_scale_shift_adaln_single = AdaLayerNormSingle(dim, 4, **kw)
        self.av_ca_a2v_gate_adaln_single = AdaLayerNormSingle(dim, 1, **kw)
        self.av_ca_audio_scale_shift_adaln_single = AdaLayerNormSingle(a_dim, 4, **kw)
        self.av_ca_v2a_gate_adaln_single = AdaLayerNormSingle(a_dim, 1, **kw)

        if not caption_proj_before_connector:
            raise ValueError("This LTX file is older than LTX 2.3; FunUI reads LTX 2.3 and 2.5.")
        if caption_projection_first_linear:
            self.caption_projection = SingleProjection(caption_channels, dim, **kw)
            self.audio_caption_projection = SingleProjection(caption_channels, a_dim, **kw)
        else:
            self.caption_projection = self.audio_caption_projection = None

        connector = {"layers": connector_num_layers, "split": rope_type in (None, "split"),     # unnamed: the connectors split, the blocks do not
                      "gated": connector_apply_gated_attention, **kw}
        self.audio_embeddings_connector = Connector(audio_connector_num_attention_heads or connector_num_attention_heads,
                                                    audio_connector_attention_head_dim or connector_attention_head_dim, **connector)
        self.video_embeddings_connector = Connector(connector_num_attention_heads, connector_attention_head_dim, **connector)

        self.transformer_blocks = nn.ModuleList([
            Block(dim, a_dim, num_attention_heads, audio_num_attention_heads, attention_head_dim, audio_attention_head_dim,
                  apply_gated_attention, cross_attention_adaln, ff_bias, audio_ff_bias, **kw) for _ in range(num_layers)])

        self.scale_shift_table = nn.Parameter(torch.empty(2, dim, **kw))
        self.proj_out = Linear(dim, in_channels, **kw)
        self.audio_scale_shift_table = nn.Parameter(torch.empty(2, a_dim, **kw))
        self.audio_proj_out = Linear(a_dim, audio_in_channels, **kw)

    def preprocess_text_embeds(self, context):
        """Text encoder states [B, L, width] -> the video and audio text halves side by side, ready for forward(). States that are
        one width for both streams (not yet split) go to both connectors."""
        if context.shape[-1] == self.cross_attention_dim + self.audio_cross_attention_dim:
            video, audio = context[..., :self.cross_attention_dim], context[..., self.cross_attention_dim:]
        else:
            video = audio = context
        if self.caption_projection is not None:                  # 2.5 keeps this projection in the text encoder's file
            video, audio = self.caption_projection(video), self.audio_caption_projection(audio)
        return torch.cat((self.video_embeddings_connector(video), self.audio_embeddings_connector(audio)), dim=-1)

    def block_layers(self, index: int) -> list:
        """The projections of one block that the video passes through, which the loader's weight formats convert. The sound's own
        layers stay as stored: they are small, so converting them gains nothing."""
        block = f"transformer_blocks.{index}"
        out = [f"{block}.{a}.{p}" for a in ("attn1", "attn2") for p in ("to_q", "to_k", "to_v", "to_out.0")]
        out += [f"{block}.ff.net.0.proj", f"{block}.ff.net.2"]
        out += [f"{block}.audio_to_video_attn.{p}" for p in ("to_q", "to_out.0")]          # the video's side of the two that join it
        return out + [f"{block}.video_to_audio_attn.{p}" for p in ("to_k", "to_v")]        # picture and sound

    def _contexts(self, context, batch):
        video, audio = torch.split(context, [self.inner_dim, self.audio_inner_dim], dim=-1)
        return video.reshape(batch, -1, self.inner_dim), audio.reshape(batch, -1, self.audio_inner_dim)

    def _modulate(self, layer, levels, batch, dtype):
        """Embed levels [B, tokens] (already scaled), one row per distinct column: (Modulation, embedding Modulation)."""
        index = None
        if levels.shape[1] > 1:
            levels, index = torch.unique(levels, dim=1, return_inverse=True)
        mod, embedded = layer(levels.flatten(), dtype)
        return Modulation(mod.reshape(batch, -1, mod.shape[-1]), index), Modulation(embedded.reshape(batch, -1, embedded.shape[-1]), index)

    def forward(self, video, audio, sigma, context, frame_rate=24.0, denoise_mask=None, audio_denoise_mask=None,
                guides=(), block=None, attend=None):
        device, dtype = video.device, video.dtype
        batch, _, frames, height, width = video.shape
        a_batch, a_channels, a_frames, a_bins = audio.shape
        sigma = torch.as_tensor(sigma, device=device, dtype=torch.float32).reshape(-1, 1).expand(batch, 1)

        vx = self.patchify_proj(video.flatten(2).transpose(1, 2))
        ax = self.audio_patchify_proj(audio.to(device=device, dtype=dtype).permute(0, 2, 1, 3).reshape(a_batch, a_frames, a_channels * a_bins))
        v_coords = video_coords(frames, height, width, self.scale, self.causal, device).expand(batch, -1, -1, -1)
        a_coords = audio_coords(a_frames, device).expand(batch, -1, -1, -1)
        if self.keyframes_abs_pos_embedding is not None:          # marks tokens that stand for one single pixel frame
            single = (v_coords[:, 0, :, 0] == 0).unsqueeze(-1).to(dtype)
            vx = vx + single * _table(self.keyframes_abs_pos_embedding, vx)

        v_levels = a_levels = sigma
        if denoise_mask is not None:
            mask = denoise_mask.to(device=device, dtype=torch.float32).expand(batch, 1, frames, height, width)
            v_levels = mask.flatten(1) * sigma
        if audio_denoise_mask is not None:
            a_levels = audio_denoise_mask.to(device=device, dtype=torch.float32)[..., 0].expand(batch, 1, a_frames).flatten(1) * sigma
        for latent, frame, loose in guides or ():                 # each picture rides behind the video's tokens, at its own moment and noise level
            tokens = self.patchify_proj(latent.to(device=device, dtype=dtype).flatten(2).transpose(1, 2)).expand(batch, -1, -1)
            v_levels = torch.cat((v_levels.expand(batch, vx.shape[1]), (sigma * loose).expand(batch, tokens.shape[1])), dim=1)
            vx = torch.cat((vx, tokens), dim=1)
            v_coords = torch.cat((v_coords, guide_coords(height, width, frame, self.scale, device).expand(batch, -1, -1, -1)), dim=2)
        own = frames * height * width                             # the tokens that are the video itself
        v_most = sigma * self.time_scale if denoise_mask is None else v_levels[:, :own].amax(dim=1, keepdim=True) * self.time_scale
        v_levels, a_levels = v_levels * self.time_scale, a_levels * self.time_scale

        v_mod, v_embedded = self._modulate(self.adaln_single, v_levels, batch, dtype)
        a_mod, a_embedded = self._modulate(self.audio_adaln_single, a_levels, batch, dtype)
        v_prompt = a_prompt = None
        if self.prompt_adaln_single is not None:
            v_prompt = self.prompt_adaln_single(v_most.flatten(), dtype)[0].reshape(batch, 1, -1)
            a_prompt = self.audio_prompt_adaln_single(a_levels.amax(dim=1), dtype)[0].reshape(batch, 1, -1)
        factor = self.av_time_scale / self.time_scale
        v_context, a_context = self._contexts(context.to(device=device, dtype=dtype), batch)

        times = v_coords.float()
        times[:, 0] = times[:, 0] * (1.0 / frame_rate)
        middle = (lambda c: (c[..., 0] + c[..., 1]) / 2.0) if self.middle else (lambda c: c[..., 0])
        cross_max = [max(self.max_pos[0], self.audio_max_pos[0])]
        a_times = a_coords.float()
        cross = {"dim": self.audio_cross_attention_dim, "heads": self.audio_heads, "split": self.split, "double": self.double, "dtype": dtype}
        c = {
            "v_context": v_context, "a_context": a_context, "v_mod": v_mod, "a_mod": a_mod, "v_prompt": v_prompt, "a_prompt": a_prompt,
            "v_pe": rope_matrix(middle(times), self.max_pos, self.inner_dim, self.heads, self.split, self.double, dtype),
            "a_pe": rope_matrix(middle(a_times), self.audio_max_pos, self.audio_inner_dim, self.audio_heads, self.split, self.double, dtype),
            "v_cross_pe": rope_matrix((times[:, 0:1, :, 0] + times[:, 0:1, :, 1]) / 2.0, cross_max, **cross),
            "a_cross_pe": rope_matrix((a_times[..., 0] + a_times[..., 1]) / 2.0, cross_max, **cross),
            # What the streams exchange follows the other stream's noise level, one for all tokens, as LTX 2.3 and 2.5 were trained: a
            # kept start picture does not change how the sound hears it.
            "a_cross": self._modulate(self.av_ca_audio_scale_shift_adaln_single, v_most, batch, dtype)[0],
            "v_cross": self._modulate(self.av_ca_video_scale_shift_adaln_single, a_levels.amax(dim=1, keepdim=True), batch, dtype)[0],
            "v_gate": self._modulate(self.av_ca_a2v_gate_adaln_single, a_levels.amax(dim=1, keepdim=True) * factor, batch, dtype)[0],
            "a_gate": self._modulate(self.av_ca_v2a_gate_adaln_single, v_most * factor, batch, dtype)[0],
        }

        hooks, attend = list(block or ()), attend or sdpa
        x = (vx, ax)
        for i, layer in enumerate(self.transformer_blocks):
            def run(state, layer=layer, i=i):
                return layer(state, c, attend=attend, info={"block_index": i, "blocks": len(self.transformer_blocks), "frames": frames, "size": (height, width),
                                                               "video_tokens": own})
            for hook in reversed(hooks):
                run = (lambda state, hook=hook, inner=run, i=i: hook(i, state, inner))
            x = run(x)
        vx, ax = x
        if guides:                                                # they have done their work
            vx = vx[:, :own]
            v_embedded = v_embedded if v_embedded.index is None else Modulation(v_embedded.data, v_embedded.index[:own])

        def finish(tokens, embedded, table, project):
            rows = _table(table, tokens)[None, None] + embedded.data[:, :, None]
            if embedded.index is not None:
                rows = rows.index_select(1, embedded.index.to(rows.device))
            shift, scale = rows[:, :, 0], rows[:, :, 1]
            return project(F.layer_norm(tokens, (tokens.shape[-1],), eps=1e-6) * (1 + scale) + shift)

        vx = finish(vx, v_embedded, self.scale_shift_table, self.proj_out)
        ax = finish(ax, a_embedded, self.audio_scale_shift_table, self.audio_proj_out)
        video_out = vx.transpose(1, 2).reshape(batch, -1, frames, height, width)
        audio_out = ax.reshape(a_batch, a_frames, a_channels, a_bins).permute(0, 2, 1, 3)
        return [video_out, audio_out]


def config_from_state_dict(state, metadata=None, prefix=""):
    """The model's settings from a state dict (tensors or shapes) and the file's header, or None for another model."""
    if f"{prefix}adaln_single.emb.timestep_embedder.linear_1.bias" not in state or f"{prefix}audio_adaln_single.linear.weight" not in state:
        return None

    def shape(value):
        return tuple(getattr(value, "shape", value))

    blocks = 0
    while f"{prefix}transformer_blocks.{blocks}.attn2.to_k.weight" in state:
        blocks += 1
    first = shape(state[f"{prefix}transformer_blocks.0.attn2.to_k.weight"])
    config = {"num_layers": blocks, "attention_head_dim": first[0] // 32, "cross_attention_dim": first[1]}
    if metadata and "config" in metadata:
        config.update(json.loads(metadata["config"]).get("transformer", {}))
    config["use_keyframes_abs_pos_embedding"] = f"{prefix}keyframes_abs_pos_embedding" in state
    return config
