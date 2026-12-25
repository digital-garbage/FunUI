"""Test helpers: load ComfyUI (skip when absent), build tiny matching models, random inputs."""

import os
import sys

import pytest
import torch

COMFY = os.environ.get("FUNUI_COMFYUI", "comfyui")          # a ComfyUI checkout to compare with
if not os.path.isdir(os.path.join(COMFY, "comfy")):
    pytest.skip("ComfyUI is not available", allow_module_level=True)

sys.path.insert(0, COMFY)
sys.argv = [sys.argv[0], "--cpu"]
import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()

import comfy.ldm.minimax.model as cm  # noqa: E402,F401
import comfy.model_base  # noqa: E402,F401
import comfy.model_detection  # noqa: E402,F401
import comfy.ops  # noqa: E402
import comfy.supported_models  # noqa: E402,F401

from engine.models.h3 import dit  # noqa: E402

OPS = comfy.ops.disable_weight_init
TOL = 1e-5

TINY = dict(hidden_size=64, num_layers=2, token_refiner_num_layers=1, num_attention_heads=2,
            attention_head_dim=32, ffn_hidden_size=96, latents_dim=8, audio_latents_dim=6, text_dim=48,
            timestep_input_dim=16, time_embed_hidden_size=48, time_embed_dim=40, rope_inv_freq_len=4)


def randomize(model, seed=0):
    g = torch.Generator().manual_seed(seed)
    for name, p in list(model.named_parameters()) + list(model.named_buffers()):
        if name.endswith("inv_freq"):
            val = torch.rand(p.shape, generator=g) * 0.9 + 0.05
        elif "norm" in name:
            val = 1.0 + 0.1 * torch.randn(p.shape, generator=g)
        else:
            val = 0.15 * torch.randn(p.shape, generator=g)
        p.data = val.to(p.dtype)


def build_pair(image=False, seed=0, **over):
    cfg = dict(TINY, **over)
    if image:
        cfg.pop("audio_latents_dim")
        cfg.setdefault("pdd_sigmas", [1.0, 0.0])
        ref = cm.MiniMaxH3ImageModel(**cfg, operations=OPS)
    else:
        ref = cm.MiniMaxH3Model(**cfg, operations=OPS)
    randomize(ref, seed)
    ref.requires_grad_(False).eval()
    mine = (dit.MiniMaxH3ImageModel if image else dit.MiniMaxH3Model)(**cfg)
    mine.load_state_dict(ref.state_dict(), strict=True)
    mine.requires_grad_(False).eval()
    return ref, mine, cfg


def rnd(*shape, seed=1):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def maxdiff(a, b):
    return max(float((x - y).abs().max()) for x, y in zip(a, b))


def call_ref(ref, video, audio, sigma, text, payload=None, **kw):
    # the way ComfyUI's apply_model calls the diffusion model
    t = torch.tensor([sigma * 1000.0], dtype=torch.float32)
    return ref.forward([video, audio], t, text, transformer_options=kw.pop("transformer_options", {}),
                       minimax_payload=payload, **kw)


def call_ref_image(ref, video, sigma, text, payload=None, **kw):
    t = torch.tensor([sigma * 1000.0], dtype=torch.float32)
    return ref.forward(video, t, text, transformer_options=kw.pop("transformer_options", {}),
                       minimax_payload=payload, **kw)
