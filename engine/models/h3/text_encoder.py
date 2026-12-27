"""MiniMax H3 text and vision conditioning encoder, in plain PyTorch.

Ported from ComfyUI 0.46.4 (GPL-3.0). Source files:
  comfy/text_encoders/minimax.py   prompt presentation, token tags, PH3 TextConnector
  comfy/text_encoders/qwen3vl.py   Qwen3-VL wrapper, vision model with DeepStack
  comfy/text_encoders/qwen35.py    Qwen35VisionModel that the Qwen3-VL vision model extends
  comfy/text_encoders/qwen_vl.py   smart_resize, image patching, mrope position ids
  comfy/text_encoders/llama.py     Qwen3 decoder, RMSNorm, rope, intermediate layer taps, configs
  comfy/sd1_clip.py                SDClipModel.process_tokens, what the sampler receives

Two models are covered:
  MiniMax H3 (Qwen3-VL-32B cut to 50 layers). The conditioning is the hidden state
  after layer 50 with no final norm (the checkpoint has no model.norm).
  P-H3-Image (Qwen3-VL-4B). Hidden states are tapped before layers 13, 19, 25, 31 and
  after layer 36 (that last one after the final norm), then the TextConnector maps
  them to 5120 channels.

The prompt has no chat template. Raw text and labels are tokenized, and each picture or
video block is spliced between <|vision_start|> and <|vision_end|> as vision embeddings.

Dtype rules follow ComfyUI's manual_cast ops. Parameters are stored in the checkpoint
dtype and cast to the input dtype at use. Embeddings and all compute are float32, as in ComfyUI, unless
`compute_dtype` asks for bfloat16 or float16 (faster and lighter, a little further from ComfyUI's numbers).
The vision tower and the text connector stay float32. The output is float32.
"""

import math
from dataclasses import dataclass, field, replace
from typing import List, NamedTuple, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

VISION_START = 151652
VISION_END = 151653
PAD_TOKEN = 151643
QWEN_IMAGE_MEAN = [0.5, 0.5, 0.5]
QWEN_IMAGE_STD = [0.5, 0.5, 0.5]
PH3_IMAGE_HIDDEN_STATES = (13, 19, 25, 31, 36)
PH3_IMAGE_TEXT_DIM = 5120
# DeepStack taps of the released vision towers, keyed by depth.
KNOWN_VISION_TOWERS = {
    27: dict(hidden_size=1152, intermediate_size=4304, deepstack_visual_indexes=(8, 16, 24)),
    24: dict(hidden_size=1024, intermediate_size=4096, deepstack_visual_indexes=(5, 11, 17)),
}


@dataclass
class VisionConfig:
    hidden_size: int = 1152
    intermediate_size: int = 4304
    depth: int = 27
    deepstack_visual_indexes: Sequence[int] = (8, 16, 24)
    out_hidden_size: int = 5120
    num_heads: int = 16
    patch_size: int = 16
    temporal_patch_size: int = 2
    in_channels: int = 3
    spatial_merge_size: int = 2
    num_position_embeddings: int = 2304


@dataclass
class H3Config:
    """Defaults are the 32B model: 64 layers cut to 50, no final norm."""
    vocab_size: int = 151936
    hidden_size: int = 5120
    intermediate_size: int = 25600
    num_hidden_layers: int = 50
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5000000.0
    mrope_section: Sequence[int] = (24, 20, 20)
    final_norm: bool = False
    vision: VisionConfig = field(default_factory=VisionConfig)
    # PH3 only: hidden state taps and the connector output width. None means no connector.
    hidden_taps: Optional[Sequence[int]] = None
    connector_dim: int = PH3_IMAGE_TEXT_DIM


# Same prefix changes the backend applies to a Hugging Face layout file before loading P-H3-Image.
HF_PREFIX_MAP = {"model.language_model.": "model.", "model.visual.": "visual.", "lm_head.": "model.lm_head."}


def convert_hf_state_dict(sd):
    out = {}
    for k, v in sd.items():
        for old, new in HF_PREFIX_MAP.items():
            if k.startswith(old):
                k = new + k[len(old):]
                break
        out[k] = v
    return out


def detect_dtype(sd, prefix=""):
    """Same rule as llama_detect: dtype of model.norm.weight, else of the first input norm."""
    for key in ("model.norm.weight", "model.layers.0.input_layernorm.weight"):
        if prefix + key in sd:
            return sd[prefix + key].dtype
    return None


def config_from_state_dict(sd, prefix="", deepstack_visual_indexes=None, hidden_taps=None):
    """Reads sizes from tensor shapes. The text_connector keys select P-H3-Image, as in ComfyUI.

    The DeepStack tap layers and the PH3 tap layers are not stored in checkpoints. The
    released depths are known, anything else needs deepstack_visual_indexes.
    """
    g = lambda k: sd[prefix + k]
    ph3 = prefix + "text_connector.proj.weight" in sd
    hidden = g("model.embed_tokens.weight").shape[1]
    head_dim = g("model.layers.0.self_attn.q_norm.weight").shape[0]
    layers = 0
    while prefix + f"model.layers.{layers}.input_layernorm.weight" in sd:
        layers += 1
    depth = 0
    while prefix + f"visual.blocks.{depth}.norm1.weight" in sd:
        depth += 1
    vis = KNOWN_VISION_TOWERS.get(depth, {})
    ds = deepstack_visual_indexes if deepstack_visual_indexes is not None else vis.get("deepstack_visual_indexes")
    if ds is None:
        raise ValueError(f"unknown vision depth {depth}, pass deepstack_visual_indexes")
    n_ds = 0
    while prefix + f"visual.deepstack_merger_list.{n_ds}.norm.weight" in sd:
        n_ds += 1
    if n_ds != len(ds):
        raise ValueError(f"checkpoint has {n_ds} deepstack mergers, deepstack_visual_indexes has {len(ds)}")
    vision = VisionConfig(
        hidden_size=g("visual.blocks.0.norm1.weight").shape[0],
        intermediate_size=g("visual.blocks.0.mlp.linear_fc1.weight").shape[0],
        depth=depth, deepstack_visual_indexes=tuple(ds),
        out_hidden_size=g("visual.merger.linear_fc2.weight").shape[0],
        num_position_embeddings=g("visual.pos_embed.weight").shape[0])
    cfg = H3Config(
        vocab_size=g("model.embed_tokens.weight").shape[0], hidden_size=hidden,
        intermediate_size=g("model.layers.0.mlp.gate_proj.weight").shape[0], num_hidden_layers=layers,
        num_attention_heads=g("model.layers.0.self_attn.q_proj.weight").shape[0] // head_dim,
        num_key_value_heads=g("model.layers.0.self_attn.k_proj.weight").shape[0] // head_dim,
        head_dim=head_dim, final_norm=ph3, vision=vision)
    if ph3:
        taps = tuple(hidden_taps) if hidden_taps is not None else PH3_IMAGE_HIDDEN_STATES
        if g("text_connector.input_mean").shape[0] != len(taps) * hidden:
            raise ValueError("text_connector input width does not match the number of hidden taps")
        cfg = replace(cfg, hidden_taps=taps, connector_dim=g("text_connector.proj.weight").shape[0])
    return cfg


# Ops that cast their parameters to the input dtype at use (comfy.ops.manual_cast).
class CastLinear(nn.Linear):
    def reset_parameters(self):
        pass

    def forward(self, x):
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return F.linear(x, self.weight.to(x.dtype), bias)


class CastConv3d(nn.Conv3d):
    def reset_parameters(self):
        pass

    def forward(self, x):
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return F.conv3d(x, self.weight.to(x.dtype), bias, self.stride, self.padding, self.dilation, self.groups)


class CastLayerNorm(nn.LayerNorm):
    def reset_parameters(self):
        pass

    def forward(self, x):
        return F.layer_norm(x, self.normalized_shape, self.weight.to(x.dtype), self.bias.to(x.dtype), self.eps)


class CastEmbedding(nn.Embedding):
    def reset_parameters(self):
        pass

    def forward(self, ids, out_dtype=None):
        weight = self.weight
        if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            weight = weight.to(out_dtype or torch.float32)
        out = F.embedding(ids, weight)
        return out if out_dtype is None else out.to(out_dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(dim, device=device, dtype=dtype))

    def forward(self, x):
        return F.rms_norm(x, self.weight.shape, weight=self.weight.to(x.dtype), eps=self.eps)


def sdpa_attend(q, k, v, mask=None):
    """Default attention kernel. q [B, H, S, D], k and v [B, Hkv, S, D], mask additive or None."""
    if k.shape[1] != q.shape[1]:
        rep = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def apply_rope(x, cos, sin, neg_sin):
    """Split-half rotary embedding, computed in the dtype of the cos/sin tables (float32)."""
    half = x.shape[-1] // 2
    t = x if x.dtype == cos.dtype else x.to(cos.dtype)
    out1 = (t[..., :half] * cos[..., :half]).addcmul_(t[..., half:], neg_sin)
    out2 = (t[..., half:] * cos[..., half:]).addcmul_(t[..., :half], sin)
    return torch.cat((out1, out2), dim=-1).type_as(x)


def rope_tables(head_dim, position_ids, theta, mrope_section, device):
    """cos, sin, -sin tables for position_ids [P, S]. P == 3 means interleaved Qwen3-VL mrope."""
    idx = torch.arange(0, head_dim, 2, device=device).float()
    inv_freq = 1.0 / (theta ** (idx / head_dim))
    inv = inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
    pos = position_ids[:, None, :].float()
    freqs = (inv.float() @ pos.float()).transpose(1, 2)
    if position_ids.shape[0] > 1:
        inter = freqs[0].clone()
        for axis, offset in ((1, 1), (2, 2)):
            sel = slice(offset, mrope_section[axis] * 3, 3)
            inter[..., sel] = freqs[axis, ..., sel]
        freqs = inter.unsqueeze(0)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = emb.cos().unsqueeze(1), emb.sin().unsqueeze(1)
    half = sin.shape[-1] // 2
    return cos, sin[..., :half], -sin[..., half:]


class Attention(nn.Module):
    def __init__(self, cfg, device=None, dtype=None):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        inner, kv = self.heads * self.head_dim, self.kv_heads * self.head_dim
        kw = dict(bias=False, device=device, dtype=dtype)
        self.q_proj = CastLinear(cfg.hidden_size, inner, **kw)
        self.k_proj = CastLinear(cfg.hidden_size, kv, **kw)
        self.v_proj = CastLinear(cfg.hidden_size, kv, **kw)
        self.o_proj = CastLinear(inner, cfg.hidden_size, **kw)
        self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps, device=device, dtype=dtype)
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps, device=device, dtype=dtype)

    def forward(self, x, rope, mask, attend):
        b, s, _ = x.shape
        q = self.q_proj(x).view(b, s, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, s, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.kv_heads, self.head_dim).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        out = attend(q, k, v, mask)
        return self.o_proj(out.transpose(1, 2).reshape(b, s, -1))


class MLP(nn.Module):
    def __init__(self, cfg, device=None, dtype=None):
        super().__init__()
        kw = dict(bias=False, device=device, dtype=dtype)
        self.gate_proj = CastLinear(cfg.hidden_size, cfg.intermediate_size, **kw)
        self.up_proj = CastLinear(cfg.hidden_size, cfg.intermediate_size, **kw)
        self.down_proj = CastLinear(cfg.intermediate_size, cfg.hidden_size, **kw)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg, device=None, dtype=None):
        super().__init__()
        self.self_attn = Attention(cfg, device, dtype)
        self.mlp = MLP(cfg, device, dtype)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, device=device, dtype=dtype)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, device=device, dtype=dtype)

    def forward(self, x, rope, mask, attend):
        x = x + self.self_attn(self.input_layernorm(x), rope, mask, attend)
        return x + self.mlp(self.post_attention_layernorm(x))


class TextModel(nn.Module):
    """The `model.` part of the checkpoint: embed_tokens, layers, optional norm."""

    def __init__(self, cfg, device=None, dtype=None):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = CastEmbedding(cfg.vocab_size, cfg.hidden_size, device=device, dtype=dtype)
        self.layers = nn.ModuleList([DecoderLayer(cfg, device, dtype) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, device=device, dtype=dtype) if cfg.final_norm else None

    def forward(self, x, position_ids, deepstack=None, visual_positions=None, taps=None, attend=None, open_rows=0):
        """x [1, S, C] float32 embeddings. Returns (last hidden, stacked taps or None).

        taps are layer indexes. Tap i is the input of layer i, and tap num_layers is the output
        after the final norm if there is one (the final-norm rule of ComfyUI's Llama2_.forward).
        The last `open_rows` rows also see the ones after them, which this left-to-right model was never trained for.
        """
        attend = attend or sdpa_attend
        cfg = self.cfg
        seq = x.shape[1]
        rope = rope_tables(cfg.head_dim, position_ids, cfg.rope_theta, cfg.mrope_section, x.device)
        mask = None
        if seq > 1:
            mask = torch.empty(seq, seq, dtype=x.dtype, device=x.device).fill_(torch.finfo(x.dtype).min / 4).triu_(1)
            if open_rows:
                mask[-open_rows:, -open_rows:] = 0
        tap_set = set(taps) if taps is not None else None
        taken = []
        for i, layer in enumerate(self.layers):
            if tap_set is not None and i in tap_set:
                taken.append(x.unsqueeze(1))
            x = layer(x, rope, mask, attend)
            # DeepStack: add the vision tower features at the picture positions after the first layers.
            if deepstack is not None and i < len(deepstack):
                x[:, visual_positions] = x[:, visual_positions] + deepstack[i].to(x)
        if self.norm is not None:
            x = self.norm(x)
        if tap_set is not None and len(self.layers) in tap_set:
            taken.append(x.unsqueeze(1))
        return x, (torch.cat(taken, dim=1) if taken else None)


# Vision tower (Qwen3-VL: Qwen3.5 vision model plus DeepStack mergers).
class VisionPatchEmbed(nn.Module):
    def __init__(self, cfg, device=None, dtype=None):
        super().__init__()
        self.cfg = cfg
        k = [cfg.temporal_patch_size, cfg.patch_size, cfg.patch_size]
        self.proj = CastConv3d(cfg.in_channels, cfg.hidden_size, kernel_size=k, stride=k, bias=True, device=device, dtype=dtype)

    def forward(self, x):
        c = self.cfg
        x = x.view(-1, c.in_channels, c.temporal_patch_size, c.patch_size, c.patch_size)
        return self.proj(x).view(-1, c.hidden_size)


class VisionMLP(nn.Module):
    def __init__(self, hidden, inter, device=None, dtype=None):
        super().__init__()
        self.linear_fc1 = CastLinear(hidden, inter, bias=True, device=device, dtype=dtype)
        self.linear_fc2 = CastLinear(inter, hidden, bias=True, device=device, dtype=dtype)

    def forward(self, x):
        return self.linear_fc2(F.gelu(self.linear_fc1(x), approximate="tanh"))


class VisionAttention(nn.Module):
    def __init__(self, hidden, heads, device=None, dtype=None):
        super().__init__()
        self.heads = heads
        self.qkv = CastLinear(hidden, hidden * 3, bias=True, device=device, dtype=dtype)
        self.proj = CastLinear(hidden, hidden, bias=True, device=device, dtype=dtype)

    def forward(self, x, rope, lengths, attend):
        seq = x.shape[0]
        q, k, v = self.qkv(x).reshape(seq, 3, self.heads, -1).permute(1, 0, 2, 3).unbind(0)
        q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        outs = []
        for qs, ks, vs in zip(q.split(lengths, 0), k.split(lengths, 0), v.split(lengths, 0)):
            qs, ks, vs = (t.transpose(0, 1).unsqueeze(0) for t in (qs, ks, vs))
            outs.append(attend(qs, ks, vs, None).transpose(1, 2).reshape(qs.shape[2], -1))
        return self.proj(torch.cat(outs, dim=0).reshape(seq, -1))


class VisionBlock(nn.Module):
    def __init__(self, cfg, device=None, dtype=None):
        super().__init__()
        self.norm1 = CastLayerNorm(cfg.hidden_size, eps=1e-6, device=device, dtype=dtype)
        self.norm2 = CastLayerNorm(cfg.hidden_size, eps=1e-6, device=device, dtype=dtype)
        self.attn = VisionAttention(cfg.hidden_size, cfg.num_heads, device, dtype)
        self.mlp = VisionMLP(cfg.hidden_size, cfg.intermediate_size, device, dtype)

    def forward(self, x, rope, lengths, attend):
        x = x + self.attn(self.norm1(x), rope, lengths, attend)
        return x + self.mlp(self.norm2(x))


class VisionMerger(nn.Module):
    """Main merger (norm before the spatial merge) or DeepStack merger (norm after it)."""

    def __init__(self, cfg, postshuffle, device=None, dtype=None):
        super().__init__()
        self.merge_dim = cfg.hidden_size * cfg.spatial_merge_size ** 2
        self.postshuffle = postshuffle
        self.norm = CastLayerNorm(self.merge_dim if postshuffle else cfg.hidden_size, eps=1e-6, device=device, dtype=dtype)
        self.linear_fc1 = CastLinear(self.merge_dim, self.merge_dim, bias=True, device=device, dtype=dtype)
        self.linear_fc2 = CastLinear(self.merge_dim, cfg.out_hidden_size, bias=True, device=device, dtype=dtype)

    def forward(self, x):
        x = self.norm(x.view(-1, self.merge_dim)) if self.postshuffle else self.norm(x).view(-1, self.merge_dim)
        return self.linear_fc2(F.gelu(self.linear_fc1(x)))


class VisionModel(nn.Module):
    def __init__(self, cfg, device=None, dtype=None):
        super().__init__()
        self.cfg = cfg
        self.patch_embed = VisionPatchEmbed(cfg, device, dtype)
        self.pos_embed = CastEmbedding(cfg.num_position_embeddings, cfg.hidden_size, device=device, dtype=dtype)
        self.num_grid_per_side = int(cfg.num_position_embeddings ** 0.5)
        self.blocks = nn.ModuleList([VisionBlock(cfg, device, dtype) for _ in range(cfg.depth)])
        self.merger = VisionMerger(cfg, False, device, dtype)
        self.deepstack_visual_indexes = list(cfg.deepstack_visual_indexes)
        self.deepstack_merger_list = nn.ModuleList([VisionMerger(cfg, True, device, dtype) for _ in self.deepstack_visual_indexes])

    def rot_pos_emb(self, grids, device):
        m = self.cfg.spatial_merge_size
        head_dim = self.cfg.hidden_size // self.cfg.num_heads
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim // 2, 2, dtype=torch.float, device=device) / (head_dim // 2)))
        max_hw = max(max(h, w) for _, h, w in grids)
        table = torch.outer(torch.arange(max_hw, device=device, dtype=inv_freq.dtype), inv_freq)
        pos = []
        for t, h, w in grids:
            rows = torch.arange(h // m, device=device)[:, None, None, None] * m + torch.arange(m, device=device)[None, None, :, None]
            cols = torch.arange(w // m, device=device)[None, :, None, None] * m + torch.arange(m, device=device)[None, None, None, :]
            rows = rows.expand(h // m, w // m, m, m).reshape(-1)
            cols = cols.expand(h // m, w // m, m, m).reshape(-1)
            coords = torch.stack((rows, cols), dim=-1)
            pos.append(coords.repeat(t, 1) if t > 1 else coords)
        return table[torch.cat(pos)].flatten(1)

    def pos_embed_interpolate(self, grids):
        n = self.num_grid_per_side
        device = self.pos_embed.weight.device
        idx_list = [[] for _ in range(4)]
        weight_list = [[] for _ in range(4)]
        for _, h, w in grids:
            h_idx = torch.linspace(0, n - 1, h, device=device)
            w_idx = torch.linspace(0, n - 1, w, device=device)
            h0, w0 = h_idx.int(), w_idx.int()
            h1, w1 = (h0 + 1).clip(max=n - 1), (w0 + 1).clip(max=n - 1)
            dh, dw = h_idx - h0, w_idx - w0
            indices = [(h0 * n)[None].T + w0[None], (h0 * n)[None].T + w1[None],
                       (h1 * n)[None].T + w0[None], (h1 * n)[None].T + w1[None]]
            weights = [(1 - dh)[None].T * (1 - dw)[None], (1 - dh)[None].T * dw[None],
                       dh[None].T * (1 - dw)[None], dh[None].T * dw[None]]
            for j in range(4):
                idx_list[j].extend(indices[j].flatten().tolist())
                weight_list[j].extend(weights[j].flatten().tolist())
        idx = torch.tensor(idx_list, dtype=torch.long, device=device)
        # The weights take the parameter dtype, as in ComfyUI.
        wt = torch.tensor(weight_list, dtype=self.pos_embed.weight.dtype, device=device)
        emb = self.pos_embed(idx) * wt[:, :, None]
        emb = emb[0] + emb[1] + emb[2] + emb[3]
        m = self.cfg.spatial_merge_size
        out = []
        for e, (t, h, w) in zip(emb.split([h * w for _, h, w in grids]), grids):
            e = e.repeat(t, 1)
            out.append(e.view(t, h // m, m, w // m, m, -1).permute(0, 1, 3, 2, 4, 5).flatten(0, 4))
        return torch.cat(out)

    def forward(self, patches, grids, attend=None):
        """patches [N, C*T*P*P] float32, grids list of (t, h, w). Returns (merged, deepstack list)."""
        attend = attend or sdpa_attend
        x = self.patch_embed(patches)
        x = x + self.pos_embed_interpolate(grids).to(x.device)
        rot = self.rot_pos_emb(grids, x.device)
        emb = torch.cat((rot, rot), dim=-1)
        cos, sin = emb.cos().unsqueeze(-2), emb.sin().unsqueeze(-2)
        half = sin.shape[-1] // 2
        rope = (cos, sin[..., :half], -sin[..., half:])
        lengths = [h * w for t, h, w in grids for _ in range(t)]
        deepstack = []
        for i, block in enumerate(self.blocks):
            x = block(x, rope, lengths, attend)
            if i in self.deepstack_visual_indexes:
                deepstack.append(self.deepstack_merger_list[self.deepstack_visual_indexes.index(i)](x))
        return self.merger(x), deepstack


class TextConnector(nn.Module):
    """P-H3-Image: [B, taps, T, C] -> [B, T, out], with the first token replaced by the sink."""

    def __init__(self, in_channels, out_channels, device=None):
        super().__init__()
        kw = dict(device=device, dtype=torch.float32)
        self.input_mean = nn.Parameter(torch.empty(in_channels, **kw))
        self.input_std = nn.Parameter(torch.empty(in_channels, **kw))
        self.proj = CastLinear(in_channels, out_channels, bias=False, **kw)
        self.output_mean = nn.Parameter(torch.empty(out_channels, **kw))
        self.output_std = nn.Parameter(torch.empty(out_channels, **kw))
        self.sink_embedding = nn.Parameter(torch.empty(out_channels, **kw))

    def forward(self, hidden_states):
        x = hidden_states.movedim(1, 2).flatten(2)
        x = (x - self.input_mean.to(x.dtype)) / self.input_std.to(x.dtype)
        x = self.proj(x)
        x = torch.addcmul(self.output_mean.to(x.dtype), x, self.output_std.to(x.dtype))
        sink = self.sink_embedding.to(x.dtype).expand(x.shape[0], 1, -1)
        return torch.cat([sink, x[:, 1:]], dim=1)


# Image and video preprocessing (qwen_vl.py, minimax.py).
def smart_resize(height, width, factor, min_pixels, max_pixels):
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def patchify(pixel_values, patch_size, temporal_patch_size, merge_size):
    """[T, C, H, W] -> (patches [t*h*w, C*T*P*P], grid (t, h, w))."""
    grid_t = pixel_values.shape[0] // temporal_patch_size
    channel = pixel_values.shape[1]
    grid_h = pixel_values.shape[2] // patch_size
    grid_w = pixel_values.shape[3] // patch_size
    patches = pixel_values.reshape(grid_t, temporal_patch_size, channel, grid_h // merge_size, merge_size,
                                   patch_size, grid_w // merge_size, merge_size, patch_size)
    patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    flat = patches.reshape(grid_t * grid_h * grid_w, channel * temporal_patch_size * patch_size * patch_size)
    return flat, (grid_t, grid_h, grid_w)


def process_image(image, patch_size=16, temporal_patch_size=2, merge_size=2, min_pixels=3136, max_pixels=12845056):
    """One picture [B, H, W, C] in [0, 1] (only the first of the batch is used) -> (patches, grid)."""
    image = image[..., :3]
    _, height, width, _ = image.shape
    img = image.permute(0, 3, 1, 2)[0]
    h_bar, w_bar = smart_resize(height, width, patch_size * merge_size, min_pixels, max_pixels)
    resized = F.interpolate(img.unsqueeze(0), size=(h_bar, w_bar), mode="bilinear", align_corners=False).squeeze(0)
    normalized = resized.clone()
    for c in range(3):
        normalized[c] = (resized[c] - QWEN_IMAGE_MEAN[c]) / QWEN_IMAGE_STD[c]
    return patchify(normalized.unsqueeze(0).repeat(temporal_patch_size, 1, 1, 1), patch_size, temporal_patch_size, merge_size)


def process_video_block(frames, patch_size=16, temporal_patch_size=2, merge_size=2, min_pixels=3136, max_pixels=12845056):
    """[2, H, W, C] frame pair -> (patches, grid) with grid_t = 1."""
    frames = frames[..., :3]
    _, height, width, _ = frames.shape
    imgs = frames.permute(0, 3, 1, 2)
    h_bar, w_bar = smart_resize(height, width, patch_size * merge_size, min_pixels, max_pixels)
    imgs = F.interpolate(imgs, size=(h_bar, w_bar), mode="bilinear", align_corners=False)
    mean = torch.tensor(QWEN_IMAGE_MEAN, device=imgs.device).view(1, 3, 1, 1)
    std = torch.tensor(QWEN_IMAGE_STD, device=imgs.device).view(1, 3, 1, 1)
    imgs = (imgs - mean) / std
    grid_h, grid_w = h_bar // patch_size, w_bar // patch_size
    patches = imgs.reshape(1, temporal_patch_size, 3, grid_h // merge_size, merge_size,
                           patch_size, grid_w // merge_size, merge_size, patch_size)
    patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return patches.reshape(grid_h * grid_w, 3 * temporal_patch_size * patch_size * patch_size), (1, grid_h, grid_w)


# Prompt presentation.
@dataclass
class VisionBlockEntry:
    """A picture or a 2-frame video block in the token list. data is [B, H, W, C] or [2, H, W, C]."""
    data: torch.Tensor
    video: bool = False


def present_prompt(encode_text, text, images=(), ref_items=None, picture_label="<Picture %d>: "):
    """Token list for a prompt: ints and VisionBlockEntry items. Same order as MiniMaxH3Tokenizer.

    encode_text maps one text segment to ids (H3Tokenizer.encode_text). ref_items is a list of
    {"type": "image" | "audio" | "video", "data": tensor, "timestamps": optional list}. Audio
    only adds its label. Without ref_items, images get picture_label % ordinal.
    """
    entries = []

    def add_text(s):
        if s:
            entries.extend(encode_text(s))

    def add_vision(data, video=False):
        entries.append(VISION_START)
        entries.append(VisionBlockEntry(data, video))
        entries.append(VISION_END)

    if ref_items:
        counters = {"image": 0, "audio": 0, "video": 0}
        for item in ref_items:
            kind = item["type"]
            counters[kind] += 1
            if kind == "image":
                add_text("<Picture %d>: " % counters["image"])
                add_vision(item["data"])
            elif kind == "audio":
                add_text("<Audio %d>: " % counters["audio"])
            elif kind == "video":
                frames = item["data"]
                timestamps = item.get("timestamps")
                if timestamps is None:
                    timestamps = [i / 2.0 for i in range(frames.shape[0])]
                if frames.shape[0] % 2 == 1:
                    frames = torch.cat([frames, frames[-1:]], dim=0)
                    timestamps = list(timestamps) + [timestamps[-1]]
                add_text("<Video %d>: " % counters["video"])
                for i in range(0, frames.shape[0], 2):
                    add_text("<%.1f seconds>" % ((timestamps[i] + timestamps[i + 1]) / 2.0))
                    add_vision(frames[i:i + 2], video=True)
    else:
        for i, img in enumerate(images):
            add_text(picture_label % (i + 1))
            add_vision(img)
    add_text(text)
    if len(entries) == 0:
        entries.append(PAD_TOKEN)
    return entries


def mrope_position_ids(spans, seq_len, device=None):
    """(3, seq_len) T/H/W ids. spans is a list of (index, size, (t, h, w)) in order. None without spans."""
    position_ids = None
    offset = 0
    for start, size, grid in spans:
        if position_ids is None:
            position_ids = torch.zeros((3, seq_len), device=device)
            position_ids[:, :start] = torch.arange(0, start, device=device)
        end = start + size
        len_max = max(grid) // 2
        start_next = len_max + start
        position_ids[:, end:] = torch.arange(start_next + offset, start_next + (seq_len - end) + offset, device=device)
        position_ids[0, start:end] = start + offset
        max_d = grid[1] // 2
        position_ids[1, start:end] = torch.arange(start + offset, start + max_d + offset, device=device).unsqueeze(1).repeat(1, math.ceil((end - start) / max_d)).flatten(0)[:end - start]
        max_d = grid[2] // 2
        position_ids[2, start:end] = torch.arange(start + offset, start + max_d + offset, device=device).unsqueeze(0).repeat(math.ceil((end - start) / max_d), 1).flatten(0)[:end - start]
        offset += len_max - (end - start)
    return position_ids


def token_tags(seq_len, spans):
    """1 for text, 0 for a whole vision block including its <|vision_start|> and <|vision_end|>."""
    tags = torch.ones(seq_len, dtype=torch.long)
    for start, size, _ in spans:
        tags[max(0, start - 1):start + size + 1] = 0
    return tags


class H3Conditioning(NamedTuple):
    embeds: torch.Tensor  # [1, S, C] float32, C is 5120 for both models
    token_tags: torch.Tensor  # [S] long, 0 for vision blocks and 1 for text
    plain: Optional[torch.Tensor] = None  # `embeds` as a single reading gives them, where the prompt was read in another way


class H3TextEncoder(nn.Module):
    """State dict keys match the ComfyUI checkpoint: model.*, visual.* and text_connector.*."""

    def __init__(self, cfg, device=None, dtype=None):
        super().__init__()
        self.cfg = cfg
        self.model = TextModel(cfg, device, dtype)
        self.compute_dtype = torch.float32
        self.visual = VisionModel(cfg.vision, device, dtype)
        if cfg.hidden_taps is not None:
            self.text_connector = TextConnector(len(cfg.hidden_taps) * cfg.hidden_size, cfg.connector_dim, device)

    def encode_entries(self, entries, attend=None, open_rows=0):
        """entries: ints and VisionBlockEntry from present_prompt. attend replaces the attention kernel.

        attend(q, k, v, mask) takes q [B, H, S, D], k and v [B, Hkv, S, D] and an additive mask
        [S, S] or None, and returns [B, H, S, D]. It is used by the decoder and the vision tower.
        """
        embed = self.model.embed_tokens
        device = embed.weight.device
        ids = [e for e in entries if not isinstance(e, VisionBlockEntry)]
        cd = self.compute_dtype
        text = embed(torch.tensor([ids], dtype=torch.long, device=device), out_dtype=cd)
        pieces, spans, deep_parts = [], [], []
        pos = 0
        cursor = 0
        run = 0
        for e in entries:
            if isinstance(e, VisionBlockEntry):
                if run:
                    pieces.append(text[:, cursor:cursor + run])
                    cursor += run
                    run = 0
                patches, grid = process_video_block(e.data) if e.video else process_image(e.data)
                merged, deep = self.visual(patches.to(device, dtype=torch.float32), [grid], attend)
                merged = merged.view(1, -1, merged.shape[-1]).to(device=device, dtype=cd)
                spans.append((pos, merged.shape[1], grid))
                deep_parts.append(deep)
                pieces.append(merged)
                pos += merged.shape[1]
            else:
                run += 1
                pos += 1
        if run:
            pieces.append(text[:, cursor:cursor + run])
        x = torch.cat(pieces, dim=1)
        seq = x.shape[1]

        position_ids = mrope_position_ids(spans, seq, device)
        deepstack = visual_positions = None
        if spans:
            visual_positions = torch.cat([torch.arange(s, s + n, device=device) for s, n, _ in spans])
            deepstack = [torch.cat([d[i] for d in deep_parts], dim=0) for i in range(len(deep_parts[0]))]
        else:
            position_ids = torch.arange(seq, device=device).unsqueeze(0)

        taps = self.cfg.hidden_taps
        last, tapped = self.model(x, position_ids, deepstack, visual_positions, taps, attend, open_rows)
        out = self.text_connector(tapped.float()) if taps is not None else last
        return H3Conditioning(out.float(), token_tags(seq, spans))

    def encode(self, tokenizer, text, images=(), ref_items=None, picture_label="<Picture %d>: ", attend=None, between=None, at_once=False, unstamp=False):
        """`between`: the prompt is read, then this text, then the prompt again, and only the rows of the second reading are kept. This model
        reads left to right, so there every word is understood in the light of the whole prompt. The answer has the rows of one reading.
        `at_once`: one reading in which every word of the prompt also sees the words after it.
        `unstamp`: what a second reading adds to all words alike is taken off again. It says "this text is repeated", not what the scene is."""
        entries = present_prompt(tokenizer.encode_text, text, images, ref_items, picture_label)
        n = len(tokenizer.encode_text(text)) if (between is not None or at_once) and text else 0
        if not n:
            return self.encode_entries(entries, attend)
        if at_once:
            plain, tags, _ = self.encode_entries(entries, attend)
            embeds = self.encode_entries(entries, attend, open_rows=n).embeds
        else:
            middle = tokenizer.encode_text(between)
            embeds, tags, _ = self.encode_entries(entries + middle + entries[-n:], attend)
            first = embeds.shape[1] - n - len(middle)
            plain, tags = embeds[:, :first], tags[:first]
            if unstamp:
                words = slice(max(0, 1 - (first - n)), n)            # without the anchor row, which stays as it is
                change = embeds[:, -n:][:, words].float() - plain[:, -n:][:, words].float()
                if change.shape[1] > 1:                              # with a single word there is nothing to tell the two apart by
                    embeds = embeds.clone()
                    embeds[:, -n:][:, words] = (plain[:, -n:][:, words].float() + change - change.mean(1, keepdim=True)).to(embeds.dtype)
        rows = torch.cat((plain[:, :-n], embeds[:, -n:]), 1)
        # The first row of any text is an anchor about fifty times larger than the rest, and the video model was trained with it in place.
        rows[:, 0] = plain[:, 0]
        return H3Conditioning(rows, tags, plain.clone())


def load_h3_state_dict(model, sd):
    """Strict load. Each tensor is cast to the dtype of its parameter, as ComfyUI's load does.

    Keys ComfyUI would ignore are dropped: model.lm_head.weight, and model.norm.weight when the
    model has no final norm. Works for meta-device models too, the tensors are assigned.
    """
    sd = dict(sd)
    sd.pop("lm_head.weight", None)
    sd.pop("model.lm_head.weight", None)
    if model.model.norm is None:
        sd.pop("model.norm.weight", None)
    params = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    out = {}
    for k, v in sd.items():
        p = params.get(k)
        out[k] = v if p is None else v.to(dtype=p.dtype)
    return model.load_state_dict(out, strict=True, assign=True)


def build_text_encoder(sd, device=None, dtype=None, deepstack_visual_indexes=None, hidden_taps=None, convert_hf=False):
    """Build the model for a state dict and load it. dtype defaults to the dtype of the norm weights."""
    if convert_hf:
        sd = convert_hf_state_dict(sd)
    cfg = config_from_state_dict(sd, deepstack_visual_indexes=deepstack_visual_indexes, hidden_taps=hidden_taps)
    dtype = dtype or detect_dtype(sd)
    with torch.device("meta"):
        model = H3TextEncoder(cfg, dtype=dtype)
    if any(k.endswith(".comfy_quant") for k in sd):
        from backend.quant import install_quantized
        sd = install_quantized(model, sd, device="meta", full_precision=True)   # as ComfyUI runs text encoders
    load_h3_state_dict(model, {k: v.to(device) if device is not None else v for k, v in sd.items()})
    return model.eval()
