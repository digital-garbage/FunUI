"""The latent upscaler against ComfyUI's, on tiny random weights (needs FUNUI_COMFYUI)."""

import pytest
import torch

from engine.models.ltx import upsampler

from . import ref as _comfy  # noqa: F401,I001  (puts ComfyUI on the path)

import comfy.ldm.lightricks.latent_upsampler as theirs  # noqa: E402
import comfy.ops  # noqa: E402


@pytest.mark.parametrize("dims, rational, scale", [(3, False, 2.0), (2, False, 2.0), (3, True, 1.5), (3, True, 2.0), (3, True, 0.75)])
def test_the_upscaler_matches(dims, rational, scale):
    config = {"in_channels": 16, "mid_channels": 32, "num_blocks_per_stage": 2, "dims": dims, "spatial_upsample": True,
              "temporal_upsample": False, "rational_resampler": rational, "spatial_scale": scale}
    torch.manual_seed(0)
    ref = theirs.LatentUpsampler.from_config(config, comfy.ops.disable_weight_init).eval()
    ours = upsampler.LatentUpsampler(config).eval()
    g = torch.Generator().manual_seed(1)
    for p in ref.parameters():                          # these layers start empty
        p.data = 0.1 * torch.randn(p.shape, generator=g)
    ours.load_state_dict(ref.state_dict(), strict=True)
    x = torch.randn(1, 16, 3, 8, 8)
    with torch.no_grad():
        torch.testing.assert_close(ours(x), ref(x))
