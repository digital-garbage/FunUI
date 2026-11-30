"""An int8 (ComfyUI comfy_quant) decoder file is read as plain weights."""

import json

import pytest

torch = pytest.importorskip("torch")

from engine.models.h3 import vae as PV


def marker(**info):
    return torch.tensor(list(json.dumps(info).encode()), dtype=torch.uint8)


def test_tensorwise_int8_is_the_stored_values_times_their_scale():
    q = torch.randint(-100, 100, (8, 16), dtype=torch.int8)
    sd = {"a.weight": q, "a.weight_scale": torch.tensor(0.5), "a.comfy_quant": marker(format="int8_tensorwise"), "a.bias": torch.zeros(8)}
    out = PV.dequantize_state_dict(sd)
    assert set(out) == {"a.weight", "a.bias"}
    assert torch.allclose(out["a.weight"].float(), q.float() * 0.5, atol=1)


def test_convrot_is_rotated_back_and_a_row_scale_is_used_per_row():
    w = torch.randn(8, 16)
    h = PV._hadamard(4)
    stored = (w.reshape(8, 4, 4) @ h).reshape(8, 16)               # the file holds W rotated per group of inputs
    scale = stored.abs().amax(dim=1) / 127
    q = torch.round(stored / scale[:, None]).to(torch.int8)
    sd = {"a.weight": q, "a.weight_scale": scale, "a.comfy_quant": marker(format="int8_tensorwise", convrot=True, convrot_groupsize=4)}
    back = PV.dequantize_state_dict(sd)["a.weight"].float()
    assert (back - w).abs().max() < 0.1


def test_other_quantisations_are_refused_by_name():
    sd = {"a.weight": torch.zeros(4, 4, dtype=torch.uint8), "a.comfy_quant": marker(format="nvfp4")}
    with pytest.raises(NotImplementedError, match="nvfp4"):
        PV.dequantize_state_dict(sd)
