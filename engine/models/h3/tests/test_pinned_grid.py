"""A pinned picture on a clip whose latent side is odd."""

import torch

from engine.models.h3 import dit
from engine.modules.block_map.tests.test_block_map import tiny_h3


def test_a_pinned_picture_fits_a_clip_with_an_odd_latent_side():
    net = tiny_h3(blocks=1).denoiser
    video, audio, text = torch.randn(1, 8, 2, 3, 5), torch.randn(1, 6, 2, 4), torch.randn(1, 4, 48)
    pin = {"resolved_frame_index": 0, "latent": torch.randn(1, 8, 1, 3, 5)}
    payload = dit.make_payload(keyframes=[pin], text_token_tags=torch.ones(4, dtype=torch.long))
    with torch.no_grad():
        v, a = net(video, audio, torch.tensor([0.5]), text, payload)
    assert v.shape == video.shape and torch.isfinite(v).all() and pin["latent"].shape[-2:] == (3, 5)
