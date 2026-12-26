"""Test helpers: load ComfyUI (skip when absent) and build a tiny LTX pair with the same weights."""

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

import comfy.ldm.lightricks.av_model as av  # noqa: E402
import comfy.ops  # noqa: E402

from engine.models.ltx import dit  # noqa: E402

TINY = dict(in_channels=8, audio_in_channels=128, num_layers=2, num_attention_heads=2, attention_head_dim=16,
            audio_num_attention_heads=2, audio_attention_head_dim=8, cross_attention_dim=32, audio_cross_attention_dim=16,
            caption_channels=40, connector_num_attention_heads=2, connector_attention_head_dim=16,
            audio_connector_num_attention_heads=2, audio_connector_attention_head_dim=8, connector_num_layers=1)

# the settings the two released versions differ from the plain defaults in
LTX23 = dict(caption_projection_first_linear=False, cross_attention_adaln=True,
             apply_gated_attention=True, connector_apply_gated_attention=True, causal_temporal_positioning=True,
             use_middle_indices_grid=True, rope_type="split", frequencies_precision="float64", av_ca_timestep_scale_multiplier=1000.0)


def randomize(model, seed=0):
    g = torch.Generator().manual_seed(seed)
    for _, p in model.named_parameters():
        p.data = 0.15 * torch.randn(p.shape, generator=g)


def build_pair(seed=0, **over):
    cfg = dict(TINY, caption_proj_before_connector=True, **over)
    ref = av.LTXAVModel(**cfg, operations=comfy.ops.disable_weight_init)
    randomize(ref, seed)
    ref.requires_grad_(False).eval()
    mine = dit.LTXAVModel(**cfg)
    mine.load_state_dict(ref.state_dict(), strict=True)
    mine.requires_grad_(False).eval()
    return ref, mine, cfg


def rnd(*shape, seed=1):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))
