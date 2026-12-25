"""fp8 weights: the block projections are kept as float8 and widened at every use, so the answer stays close to the plain model's."""

import torch

from engine.models.h3.server import fp8_denoiser
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.few_step.pi_h3.tests.test_pi_h3 import forward


def test_projections_become_float8_and_the_answer_stays_close():
    model = tiny_h3(blocks=8)
    plain = forward(model)
    note = fp8_denoiser(model.denoiser)
    assert "12 layers in blocks 2-4" in note
    assert model.denoiser.blocks[2].attn.qkv_proj.weight.dtype == torch.float8_e4m3fn
    assert model.denoiser.blocks[4].mlp.fc2.weight.dtype == torch.float8_e4m3fn
    assert model.denoiser.blocks[0].attn.qkv_proj.weight.dtype == torch.float32 and model.denoiser.blocks[7].mlp.fc2.weight.dtype == torch.float32
    out = forward(model)
    assert torch.isfinite(out).all() and (out - plain).abs().mean() < 0.5 * plain.abs().mean()
    assert "nothing to convert" in fp8_denoiser(model.denoiser)
