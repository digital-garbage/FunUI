"""The LTX sound decoder in audio_vae.py against ComfyUI's, same random weights, the LTX 2.3 layout made small."""

import json

import pytest
import torch

from .ref import rnd

import comfy.ldm.lightricks.vae.audio_vae as av  # noqa: E402  (after ref has set ComfyUI up)

from engine.models.ltx.audio_vae import SoundDecoder  # noqa: E402

AUDIO = {"model": {"params": {"ddconfig": {
    "double_z": True, "mel_bins": 64, "z_channels": 8, "resolution": 256, "downsample_time": False, "in_channels": 2,
    "out_ch": 2, "ch": 8, "ch_mult": [1, 2, 4], "num_res_blocks": 1, "attn_resolutions": [], "dropout": 0.0,
    "mid_block_add_attention": False, "norm_type": "pixel", "causality_axis": "height"}, "sampling_rate": 16000}},
    "preprocessing": {"stft": {"filter_length": 1024, "hop_length": 160}}}
STAGE = {"resblock": "AMP1", "stereo": True, "use_tanh_at_final": False, "activation": "snakebeta", "use_bias_at_final": False,
         "resblock_kernel_sizes": [3, 7], "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5]]}
VOCODER = {"vocoder": dict(STAGE, upsample_initial_channel=64, upsample_rates=[5, 2, 2, 2, 2, 2], upsample_kernel_sizes=[11, 4, 4, 4, 4, 4]),
           "bwe": dict(STAGE, upsample_initial_channel=32, upsample_rates=[6, 5, 2, 2, 2], upsample_kernel_sizes=[12, 11, 4, 4, 4],
                       apply_final_activation=False, input_sampling_rate=16000, output_sampling_rate=48000, hop_length=80,
                       n_fft=512, win_size=512, num_mels=64)}


def ours(state):
    """The reference wraps the two parts as autoencoder.* and vocoder.*; the file (and ours) say audio_vae.* and vocoder.*."""
    return {k.replace("autoencoder.", "audio_vae.", 1): v for k, v in state.items() if ".encoder." not in k}


@pytest.fixture(scope="module")
def pair():
    ref = av.AudioVAE(metadata={"config": json.dumps({"audio_vae": AUDIO, "vocoder": VOCODER})})
    g = torch.Generator().manual_seed(0)
    for name, p in ref.named_parameters():
        p.data = (0.3 if name.endswith(("alpha", "beta")) else 0.1) * torch.randn(p.shape, generator=g)
    for name, b in ref.named_buffers():
        if name.endswith("std-of-means"):
            b.copy_(torch.rand(b.shape, generator=g) + 0.5)
        elif name.endswith("mean-of-means"):
            b.copy_(torch.randn(b.shape, generator=g))
        elif name.endswith(("forward_basis", "inverse_basis", "mel_basis")):
            b.copy_(0.05 * torch.rand(b.shape, generator=g))
    ref.requires_grad_(False).eval()
    mine = SoundDecoder(AUDIO, VOCODER)
    mine.load_state_dict(ours(ref.state_dict()), strict=True)
    mine.requires_grad_(False).eval()
    return ref, mine


@pytest.mark.parametrize("frames", [1, 2, 7])
def test_decode(pair, frames):
    ref, mine = pair
    latent = rnd(1, 8, frames, 16)
    want = ref.decode(latent.clone())
    got = mine(latent)
    assert got.shape == want.shape and mine.sample_rate == 48000 == ref.output_sample_rate
    assert (got - want).abs().max() <= 5e-5
    assert want.abs().max() > 0.1                               # the comparison is not of two silences


def test_other_layouts_are_refused():
    with pytest.raises(ValueError, match="does not read"):
        SoundDecoder(AUDIO, dict(VOCODER, vocoder=dict(VOCODER["vocoder"], resblock="1")))
    with pytest.raises(ValueError, match="does not read"):
        SoundDecoder(AUDIO, VOCODER["vocoder"])
