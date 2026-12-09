import types

import torch

from backend import quant
from backend.quant import Int8RotLinear


def make():
    lin = Int8RotLinear(512, 256, True, group=256)
    torch.manual_seed(0)
    lin.weight.copy_(torch.randint(-127, 127, (256, 512), dtype=torch.int8))
    lin.weight_scale.copy_(torch.rand(256, 1) * 0.01 + 0.001)
    lin.bias.data = torch.randn(256)
    return lin


def test_on_the_cpu_the_fused_kernel_is_never_asked(monkeypatch):
    lin = make()
    x = torch.randn(40, 512, dtype=torch.bfloat16)
    calls = []
    monkeypatch.setattr(quant, "kitchen", lambda: types.SimpleNamespace(int8_linear=lambda *a, **k: calls.append(1)))
    lin(x)
    assert not calls


def test_a_fused_kernel_that_disagrees_or_fails_is_turned_off(monkeypatch):
    lin = make()
    x = torch.randn(40, 512, dtype=torch.bfloat16)
    monkeypatch.setattr(quant, "_BROKEN", set())
    monkeypatch.setattr(quant, "_CHECKED", set())
    bad = types.SimpleNamespace(int8_linear=lambda v, w, s, b, **kw: torch.zeros(v.shape[0], 256, dtype=v.dtype))
    monkeypatch.setattr(quant, "kitchen", lambda: bad)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    # exercise _fused directly with a tensor that claims to be on a card
    class Dev:
        type = "cuda"
    probe = types.SimpleNamespace(device=Dev(), dtype=torch.bfloat16, shape=x.shape, reshape=x.reshape)
    monkeypatch.setattr(lin, "_plain", lambda v: lin.forward(v) if False else torch.ones(v.shape[0], 256))
    assert lin._fused(probe) is None and "int8_linear" in quant._BROKEN


def test_the_swiglu_form_equals_activating_first_and_calling_the_layer():
    lin = Int8RotLinear(512, 256, True, group=256)
    torch.manual_seed(1)
    lin.weight.copy_(torch.randint(-127, 127, (256, 512), dtype=torch.int8))
    lin.weight_scale.copy_(torch.rand(256, 1) * 0.01 + 0.001)
    lin.bias.data = torch.randn(256)
    h = torch.randn(10, 1024, dtype=torch.bfloat16)
    gate, up = h.chunk(2, dim=-1)
    want = lin(torch.nn.functional.silu(gate) * up)
    assert torch.equal(lin.forward_swiglu(h.clone()), want)
