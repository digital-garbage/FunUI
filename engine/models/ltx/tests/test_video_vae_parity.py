"""The LTX video autoencoder in video_vae.py against ComfyUI's, same random weights, the LTX 2.3 block layout made small."""

import pytest
import torch

from .ref import randomize, rnd  # noqa: F401

import comfy.ldm.lightricks.vae.causal_video_autoencoder as cva  # noqa: E402  (after ref has set ComfyUI up)

from engine.models.ltx.video_vae import VideoVAE  # noqa: E402

LAYOUT = {
    "dims": 3, "in_channels": 3, "out_channels": 3, "latent_channels": 128, "scaling_factor": 1.0, "norm_layer": "pixel_norm",
    "patch_size": 4, "latent_log_var": "uniform", "causal_decoder": False, "timestep_conditioning": False,
    "spatial_padding_mode": "zeros", "encoder_base_channels": 8, "decoder_base_channels": 8,
    "encoder_blocks": [["res_x", {"num_layers": 1}], ["compress_space_res", {"multiplier": 2}], ["res_x", {"num_layers": 1}],
                       ["compress_time_res", {"multiplier": 2}], ["res_x", {"num_layers": 1}], ["compress_all_res", {"multiplier": 2}],
                       ["res_x", {"num_layers": 1}], ["compress_all_res", {"multiplier": 1}], ["res_x", {"num_layers": 1}]],
    "decoder_blocks": [["res_x", {"num_layers": 1}], ["compress_space", {"multiplier": 2}], ["res_x", {"num_layers": 1}],
                       ["compress_time", {"multiplier": 2}], ["res_x", {"num_layers": 1}], ["compress_all", {"multiplier": 1}],
                       ["res_x", {"num_layers": 1}], ["compress_all", {"multiplier": 2}], ["res_x", {"num_layers": 1}]],
}


@pytest.fixture(scope="module")
def pair():
    ref = cva.VideoVAE(config=dict(LAYOUT))
    randomize(ref)
    g = torch.Generator().manual_seed(5)
    ref.per_channel_statistics.get_buffer("std-of-means").copy_(torch.rand(128, generator=g) + 0.5)
    ref.per_channel_statistics.get_buffer("mean-of-means").copy_(torch.randn(128, generator=g))
    ref.requires_grad_(False).eval()
    mine = VideoVAE(dict(LAYOUT))
    mine.load_state_dict(ref.state_dict(), strict=True)
    mine.requires_grad_(False).eval()
    return ref, mine


@pytest.mark.parametrize("frames", [1, 9, 17])
def test_decode(pair, frames):
    ref, mine = pair
    latent = rnd(1, 128, (frames - 1) // 8 + 1, 2, 3)
    want = ref.decode(latent.clone())
    got = mine.decode(latent)
    assert got.shape == want.shape == (1, 3, frames, 64, 96)
    assert (got - want).abs().max() <= 2e-5 * max(1.0, float(want.abs().max()))


@pytest.mark.parametrize("frames", [1, 9, 17, 20])
def test_encode(pair, frames):
    ref, mine = pair
    pictures = rnd(1, 3, frames, 64, 96).clamp(-1, 1)
    want = ref.encode(pictures.clone())
    got = mine.encode(pictures)
    assert got.shape == want.shape
    assert (got - want).abs().max() <= 2e-5 * max(1.0, float(want.abs().max()))


def test_other_layouts_are_refused():
    with pytest.raises(ValueError, match="does not read"):
        VideoVAE(dict(LAYOUT, timestep_conditioning=True))
    with pytest.raises(ValueError, match="does not read"):
        VideoVAE(dict(LAYOUT, decoder_blocks=[["res_x", {"num_layers": 1, "inject_noise": True}]]))
