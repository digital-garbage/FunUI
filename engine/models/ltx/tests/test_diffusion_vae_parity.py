"""LTX 2.5's video VAE against ComfyUI's, tiny sizes, float32 CPU."""

import pytest
import torch

from .ref import comfy

import comfy.ldm.lightricks.vae.na_diffusion_decoder as na  # noqa: E402  (after ref has set ComfyUI up)

from engine.models.ltx.video_vae import VideoVAE, decode_tiled  # noqa: E402

CONFIG = {
    "_class_name": "CausalDiffusionVAE", "model_output_type": "x0",
    "encoder": {"blocks": [["res_x", {"num_layers": 1}], ["compress_space_res", {"multiplier": 2}],
                           ["compress_time_res", {"multiplier": 2}], ["compress_all_res", {"multiplier": 2}],
                           ["compress_all_res", {"multiplier": 1}]],
                "patch_size": 4, "latent_log_var": "constant", "norm_layer": "pixel_norm", "base_channels": 8,
                "spatial_padding_mode": "zeros"},
    "decoder": {"patch_size": 4, "head_dim": 16, "stage_channels": [128, 64, 32, 32, 16], "stage_depths": [1, 1, 1, 1, 2],
                "stage_kernels": [[3, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3], [5, 5, 5]],
                "upsamples": [[[1, 2, 2], 2], [[2, 1, 1], 2], [[2, 2, 2], 1], [[2, 2, 2], 2]], "stage5_kernel": [5, 5, 5],
                "t_emb_dim": 24, "default_num_inference_steps": 1, "timestep_scale_multiplier": 1000.0},
}


@pytest.fixture(scope="module")
def pair():
    ref = na.CausalDiffusionVAE(CONFIG)
    g = torch.Generator().manual_seed(0)
    state = {}
    for name, value in ref.state_dict().items():
        if name.endswith("std-of-means"):
            state[name] = 0.5 + torch.rand(value.shape, generator=g)
        elif name.endswith("norm.weight") or "norm1" in name or "norm2" in name or name.endswith("norm_out.weight"):
            state[name] = 0.5 + torch.rand(value.shape, generator=g)
        else:
            state[name] = 0.1 * torch.randn(value.shape, generator=g)
    ref.load_state_dict(state)
    ref.requires_grad_(False).eval()
    mine = VideoVAE(CONFIG)
    mine.load_state_dict(state, strict=True)
    mine.requires_grad_(False).eval()
    return ref, mine


@pytest.mark.parametrize("frames,rows,columns", [(1, 2, 3), (3, 2, 2)])
def test_decode(pair, frames, rows, columns):
    ref, mine = pair
    latent = torch.randn(1, 128, frames, rows, columns, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        want, got = ref.decode(latent), mine.decode(latent)
    assert got.shape == want.shape == (1, 3, 8 * frames - 7, 32 * rows, 32 * columns)
    assert want.abs().max() > 0.1 and (got - want).abs().max() <= 2e-4


def test_encode(pair):
    ref, mine = pair
    pictures = torch.rand(1, 3, 9, 64, 64, generator=torch.Generator().manual_seed(2)) * 2 - 1
    with torch.no_grad():
        want, got = ref.encode(pictures), mine.encode(pictures)
    assert got.shape == want.shape == (1, 128, 2, 2, 2) and (got - want).abs().max() <= 2e-5


def test_a_long_clip_decodes_in_tiles(pair):
    _, mine = pair
    latent = torch.randn(1, 128, 4, 2, 3, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        out = decode_tiled(mine, latent, tile=(2, 2, 2), overlap=(1, 1, 1))
    assert out.shape == (1, 3, 25, 64, 96) and torch.isfinite(out).all()
