import pytest

torch = pytest.importorskip("torch")

from backend.quant import Int8RotLinear, hadamard, install_quantized, read_tag  # noqa: E402

ck = pytest.importorskip("comfy_kitchen.backends.eager.quantization")


def make(out_f=48, in_f=512, group=256, seed=0):
    torch.manual_seed(seed)
    w = torch.randn(out_f, in_f) * 0.05
    w[3, 7] = 4.0                                         # an outlier, the case rotation exists for
    q, scale = ck.quantize_int8_convrot_weight(w, group)
    return w, q, scale


def test_hadamard_matches_comfy_kitchen_and_is_its_own_inverse():
    from comfy_kitchen.tensor.int8_utils import _build_hadamard
    for n in (4, 16, 64, 256):
        h = hadamard(n)
        assert torch.allclose(h, _build_hadamard(n), atol=1e-7)
        assert torch.allclose(h @ h, torch.eye(n), atol=1e-6)
    with pytest.raises(ValueError):
        hadamard(128)


def test_int8_rot_linear_matches_the_dequantized_weight():
    w, q, scale = make()
    layer = Int8RotLinear(512, 48, True, 256)
    layer.weight.copy_(q)
    layer.weight_scale.copy_(scale.reshape(48, 1))
    layer.bias.data.normal_()
    ref_w = ck.dequantize_int8_convrot_weight(q, scale, 256)
    assert torch.allclose(layer.dequantized(), ref_w, atol=1e-6)
    x = torch.randn(5, 512)
    want = torch.nn.functional.linear(x, ref_w, layer.bias)
    assert (layer(x) - want).abs().max() < 1e-4
    assert (ref_w - w).abs().max() < 0.05                 # and the int8 copy is close to the original


def test_install_swaps_tagged_layers_and_refuses_unknown_formats():
    w, q, scale = make()
    model = torch.nn.Sequential(torch.nn.Linear(512, 48), torch.nn.Linear(48, 4))
    tag = torch.tensor(list(b'{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}'), dtype=torch.uint8)
    state = {"0.weight": q, "0.weight_scale": scale.reshape(48, 1), "0.bias": torch.zeros(48), "0.comfy_quant": tag,
             "1.weight": torch.randn(4, 48), "1.bias": torch.zeros(4)}
    assert read_tag(tag)["convrot"] is True
    rest = install_quantized(model, state)
    model.load_state_dict(rest, strict=True)
    assert isinstance(model[0], Int8RotLinear)
    x = torch.randn(2, 512)
    ref = torch.nn.functional.linear(x, ck.dequantize_int8_convrot_weight(q, scale, 256))
    assert (model[0](x) - ref).abs().max() < 1e-4
    bad = dict(state, **{"0.comfy_quant": torch.tensor(list(b'{"format": "mystery"}'), dtype=torch.uint8)})
    with pytest.raises(ValueError, match="mystery"):
        install_quantized(torch.nn.Sequential(torch.nn.Linear(512, 48), torch.nn.Linear(48, 4)), bad)
