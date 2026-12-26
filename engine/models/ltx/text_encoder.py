"""LTX 2.3's text reader: Gemma 3 12B (text only) and the projection that turns all its hidden states into the text the
denoiser reads, in plain torch.

Ported from ComfyUI (GPL-3.0), comfy/text_encoders/llama.py and lt.py. The Gemma weights keep the names of the released
text encoder file ("model.layers.N..."), which also carries the tokenizer as a "spiece_model" tensor; the projection is in
the LTX checkpoint ("text_embedding_projection.").

The prompt is read as written, after a start token, with no chat template.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["GemmaConfig", "Gemma", "TextProjection", "Tokenizer", "config_from_state_dict", "encode"]

BOS = 2
END_OF_TURN, IMAGE_TOKEN = 106, 262144


@dataclass
class GemmaConfig:
    vocab_size: int = 262208
    hidden_size: int = 3840
    intermediate_size: int = 15360
    num_hidden_layers: int = 48
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 256
    window: int = 1024             # five layers in six see only this many tokens back; the sixth sees everything


def config_from_state_dict(state):
    """Sizes from the tensors (or their shapes) of a Gemma 3 text model."""
    def shape(key):
        value = state[key]
        return tuple(getattr(value, "shape", value))

    layers = 0
    while f"model.layers.{layers}.input_layernorm.weight" in state:
        layers += 1
    if "model.layers.0.pre_feedforward_layernorm.weight" not in state or "model.layers.0.self_attn.q_norm.weight" not in state:
        raise ValueError("This text encoder is not Gemma 3.")
    vocab, hidden = shape("model.embed_tokens.weight")
    head_dim = shape("model.layers.0.self_attn.q_norm.weight")[0]
    return GemmaConfig(vocab_size=vocab, hidden_size=hidden, num_hidden_layers=layers, head_dim=head_dim,
                       intermediate_size=shape("model.layers.0.mlp.gate_proj.weight")[0],
                       num_attention_heads=shape("model.layers.0.self_attn.q_proj.weight")[0] // head_dim,
                       num_key_value_heads=shape("model.layers.0.self_attn.k_proj.weight")[0] // head_dim)


class Linear(nn.Linear):
    def reset_parameters(self):
        return None

    def forward(self, x):
        bias = None if self.bias is None else self.bias.to(device=x.device, dtype=x.dtype)
        return F.linear(x, self.weight.to(device=x.device, dtype=x.dtype), bias)


class RMSNorm(nn.Module):
    """Gemma 3 stores its norm weights as the difference from one."""

    def __init__(self, dim, **kw):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim, **kw))

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x) + 1.0, 1e-6)


def _rope(positions, head_dim, theta, scale):
    inverse = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=positions.device).float() / head_dim)) / scale
    angles = positions[:, None].float() * inverse[None]
    return angles.cos(), angles.sin()


def _rotate(x, tables):
    """x [B, heads, S, head_dim]: each head's first half turns against its second half."""
    cos, sin = (t.to(x) for t in tables)
    first, second = x.chunk(2, dim=-1)
    return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)


class Attention(nn.Module):
    def __init__(self, c, **kw):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        self.q_proj = Linear(c.hidden_size, self.heads * c.head_dim, bias=False, **kw)
        self.k_proj = Linear(c.hidden_size, self.kv_heads * c.head_dim, bias=False, **kw)
        self.v_proj = Linear(c.hidden_size, self.kv_heads * c.head_dim, bias=False, **kw)
        self.o_proj = Linear(self.heads * c.head_dim, c.hidden_size, bias=False, **kw)
        self.q_norm = RMSNorm(c.head_dim, **kw)
        self.k_norm = RMSNorm(c.head_dim, **kw)

    def forward(self, x, tables, mask):
        b, s, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, s, self.heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(self.k_proj(x).view(b, s, self.kv_heads, self.head_dim).transpose(1, 2))
        v = self.v_proj(x).view(b, s, self.kv_heads, self.head_dim).transpose(1, 2)
        q, k = _rotate(q, tables), _rotate(k, tables)
        k, v = (t.repeat_interleave(self.heads // self.kv_heads, dim=1) for t in (k, v))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o_proj(out.transpose(1, 2).reshape(b, s, -1))


class MLP(nn.Module):
    def __init__(self, c, **kw):
        super().__init__()
        self.gate_proj = Linear(c.hidden_size, c.intermediate_size, bias=False, **kw)
        self.up_proj = Linear(c.hidden_size, c.intermediate_size, bias=False, **kw)
        self.down_proj = Linear(c.intermediate_size, c.hidden_size, bias=False, **kw)

    def forward(self, x):
        return self.down_proj(F.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, c, **kw):
        super().__init__()
        self.self_attn = Attention(c, **kw)
        self.mlp = MLP(c, **kw)
        self.input_layernorm = RMSNorm(c.hidden_size, **kw)
        self.post_attention_layernorm = RMSNorm(c.hidden_size, **kw)
        self.pre_feedforward_layernorm = RMSNorm(c.hidden_size, **kw)
        self.post_feedforward_layernorm = RMSNorm(c.hidden_size, **kw)

    def forward(self, x, tables, mask):
        x = x + self.post_attention_layernorm(self.self_attn(self.input_layernorm(x), tables, mask))
        return x + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(x)))


class _Body(nn.Module):
    def __init__(self, c, **kw):
        super().__init__()
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size, **kw)
        self.layers = nn.ModuleList([Layer(c, **kw) for _ in range(c.num_hidden_layers)])
        self.norm = RMSNorm(c.hidden_size, **kw)


class Gemma(nn.Module):
    def __init__(self, config, dtype=None, device=None):
        super().__init__()
        self.config = config
        self.model = _Body(config, dtype=dtype, device=device)

    def hidden_states(self, ids, dtype=None):
        """ids [S] -> an iterator over the hidden states [1, S, hidden]: the embeddings, each layer's output but the
        last as it is, and the last one normalized. One at a time, so that all 49 need not be held at once."""
        c, body = self.config, self.model
        weight = body.embed_tokens.weight
        compute = dtype or (weight.dtype if weight.dtype in (torch.float32, torch.bfloat16) else torch.float32)
        x = F.embedding(ids[None], weight).to(compute) * c.hidden_size ** 0.5
        s = ids.shape[0]
        positions = torch.arange(s, device=ids.device)
        every = _rope(positions, c.head_dim, 1000000.0, 8.0)
        near = _rope(positions, c.head_dim, 10000.0, 1.0)
        causal = torch.ones(s, s, dtype=torch.bool, device=ids.device).tril()
        windowed = causal & ~torch.ones_like(causal).tril(-c.window)
        for i, layer in enumerate(body.layers):
            yield x
            sees_all = i % 6 == 5
            x = layer(x, every if sees_all else near, causal if sees_all else windowed)
        yield body.norm(x)


class TextProjection(nn.Module):
    """All hidden states of every token, each brought to unit size, side by side, to the video and the audio width."""

    def __init__(self, width_in, video_dim=4096, audio_dim=2048, hidden_size=3840, dtype=None, device=None):
        super().__init__()
        self.video_aggregate_embed = Linear(width_in, video_dim, dtype=dtype, device=device)
        self.audio_aggregate_embed = Linear(width_in, audio_dim, dtype=dtype, device=device)
        self.hidden_size = hidden_size

    def forward(self, states):
        """states: an iterable of [1, S, hidden] -> [1, S, video_dim + audio_dim]."""
        joined = torch.stack([s * torch.rsqrt(torch.mean(s ** 2, dim=-1, keepdim=True) + 1e-6) for s in states], dim=-1)
        joined = joined.flatten(start_dim=2)
        video = self.video_aggregate_embed(joined * math.sqrt(self.video_aggregate_embed.out_features / self.hidden_size))
        audio = self.audio_aggregate_embed(joined * math.sqrt(self.audio_aggregate_embed.out_features / self.hidden_size))
        return torch.cat((video, audio), dim=-1)


class Tokenizer:
    """The sentencepiece model that travels inside the text encoder file."""

    def __init__(self, model_bytes):
        import sentencepiece

        self.piece = sentencepiece.SentencePieceProcessor(model_proto=bytes(model_bytes), add_bos=True, add_eos=False)

    def __call__(self, text):
        """The ids of the text after the start token; the two markers a prompt may name stay single tokens."""
        ids, special = [BOS], {"<end_of_turn>": END_OF_TURN, "<image_soft_token>": IMAGE_TOKEN}
        rest = text
        while rest:
            found = min(((rest.find(mark), mark) for mark in special if mark in rest), default=None)
            part = rest if found is None else rest[:found[0]]
            ids += self.piece.encode(part)[1:]                  # without the start token the model adds by itself
            if found is None:
                break
            ids.append(special[found[1]])
            rest = rest[found[0] + len(found[1]):]
        return ids


@torch.no_grad()
def encode(gemma, projection, ids, dtype=None):
    """Token ids -> the states preprocess_text_embeds() of the denoiser takes. `dtype`: what Gemma computes in."""
    device = gemma.model.embed_tokens.weight.device
    return projection(gemma.hidden_states(torch.tensor(ids, device=device), dtype))
