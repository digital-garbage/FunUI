"""Packed Comfy W6A8 checkpoint loading, independent of optional CUDA packages."""
import json

import pytest
import torch
from torch import nn

from backend.quant import Int8RotLinear, install_quantized


def fixture(group=16):
    codes = torch.arange(256 * 5).reshape(5, -1) % 64
    low = (codes[:, ::2] % 16) + 16 * (codes[:, 1::2] % 16)
    high = sum((codes[:, i::4] // 16) * (4 ** i) for i in range(4))
    scales = torch.tensor([0.5, 1.5, 3., 6.]).repeat(5, 64 // group).to(torch.float8_e4m3fn)
    tag = {"format": "w6a8_int8", "params": {"group_size": group}}
    return {
        "0.weight": torch.cat((low, high), 1).to(torch.int8),
        "0.weight_s_rel": scales,
        "0.weight_s_channel": torch.arange(1., 6.) / 100,
        "0.bias": torch.arange(5.),
        "0.comfy_quant": torch.tensor(list(json.dumps(tag).encode()), dtype=torch.uint8),
    }, ((codes - 32) * scales.float().repeat_interleave(group, 1)).round().clamp(-127, 127).to(torch.int8)


@pytest.mark.parametrize("group", [16, 32])
@pytest.mark.parametrize("raw", [True, False])
def test_w6a8_linear(group, raw):
    state, expected = fixture(group)
    if raw:
        state["0.weight_s_rel"] = state["0.weight_s_rel"].view(torch.uint8)
    model = nn.Sequential(nn.Linear(256, 5, device="meta"))
    model.load_state_dict(install_quantized(model, state), strict=True, assign=True)
    assert isinstance(model[0], Int8RotLinear) and model[0].group == 256
    assert torch.equal(model[0].weight, expected)
    ref = Int8RotLinear(256, 5, True)
    ref.load_state_dict(dict(weight=expected, weight_scale=state["0.weight_s_channel"][:, None], bias=state["0.bias"]))
    x = torch.randn(2, 3, 256)
    assert torch.equal(model(x), ref(x))


@pytest.mark.parametrize("key", ["weight", "weight_s_rel", "weight_s_channel"])
def test_invalid_w6a8(key):
    state, _ = fixture()
    state["0." + key] = state["0." + key][:-1]
    with pytest.raises(ValueError, match="0: w6a8_int8 needs " + key):
        install_quantized(nn.Sequential(nn.Linear(256, 5)), state)


def test_h3_loader_handles_packed_input_width_and_qkv(monkeypatch):
    from engine.models.h3 import server, dit
    from engine.models.h3.tests.test_training_step import TINY
    state = dit.MiniMaxH3Model(**{**TINY, "text_dim": 64}, dtype=torch.float32).state_dict()
    for prefix in ("blocks.0.attn.qkv_proj", "condition_proj"):
        rows, width = state[prefix + ".weight"].shape
        state[prefix + ".weight"] = torch.zeros(rows, width * 3 // 4, dtype=torch.int8)
        state[prefix + ".weight_s_rel"] = torch.ones(rows, width // 16).to(torch.float8_e4m3fn)
        state[prefix + ".weight_s_channel"] = torch.ones(rows)
        tag = {"format": "w6a8_int8", "convrot_groupsize": 64}
        state[prefix + ".comfy_quant"] = torch.tensor(list(json.dumps(tag).encode()), dtype=torch.uint8)
    monkeypatch.setattr(server.weights, "mapped", lambda *a, **kw: state)
    monkeypatch.setattr(server.weights, "header", lambda path: ({}, {}))
    net = server.load_denoiser("tiny.safetensors")
    assert net.condition_proj.in_features == 64
    assert isinstance(net.blocks[0].attn.qkv_proj, Int8RotLinear)
