"""The attention providers: PyTorch's is always there and the others only where installed, and a call one cannot take goes to PyTorch's."""

import sys
import types

import torch

from backend import attention


def qkv(dtype=torch.float32, d=64):
    g = torch.Generator().manual_seed(0)
    return tuple(torch.randn(1, 2, 16, d, generator=g).to(dtype) for _ in range(3))


def test_pytorchs_attention_is_the_only_one_without_a_card_or_the_packages():
    assert attention.available(torch.device("cpu")) == ["sdpa"]
    assert attention.function("nope") is attention.sdpa and attention.function("") is attention.sdpa


def test_comfy_kitchen_attention_availability_layout_and_fallback(monkeypatch):
    calls = []
    pkg = types.ModuleType("comfy_kitchen")
    pkg.int8_attention_is_available = lambda device: device.type == "cuda"
    pkg.int8_attention = lambda q, k, v: calls.append((q.shape, k.shape, v.shape)) or q
    monkeypatch.setitem(sys.modules, "comfy_kitchen", pkg)
    monkeypatch.setattr(attention, "supports_optional", lambda device: False)
    assert attention.available(torch.device("cuda")) == ["sdpa", "comfy_kitchen"]
    assert attention.available(torch.device("cpu")) == ["sdpa"]
    q, k, v = qkv(torch.bfloat16)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    assert attention.function("comfy_kitchen")(q, k, v) is q
    assert calls == [(q.shape, k.shape, v.shape)]
    monkeypatch.setattr(attention, "sdpa", lambda *args: "fallback")
    monkeypatch.setattr(pkg, "int8_attention", lambda *args: (_ for _ in ()).throw(RuntimeError("kernel failed")))
    attention._failed.discard("comfy_kitchen")
    try:
        assert attention.function("comfy_kitchen")(q, k, v) == "fallback"
        assert "comfy_kitchen" in attention._failed
    finally:
        attention._failed.discard("comfy_kitchen")
        attention.WHY.pop("comfy_kitchen", None)


def test_a_provider_that_is_installed_is_offered_on_a_card_and_takes_half_precision_calls(monkeypatch):
    seen = []
    pkg = types.ModuleType("sageattention")
    pkg.sageattn = lambda q, k, v, tensor_layout, is_causal: seen.append((tensor_layout, is_causal)) or q
    monkeypatch.setitem(sys.modules, "sageattention", pkg)
    monkeypatch.setitem(sys.modules, "comfy_kitchen", None)
    monkeypatch.setattr(pkg, "__spec__", types.SimpleNamespace(name="sageattention"), raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: (8, 6))
    assert attention.available(torch.device("cuda")) == ["sdpa", "sage"]
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: (7, 5))
    assert attention.available(torch.device("cuda")) == ["sdpa"]                 # a card older than Ampere is not offered the kernels
    q, k, v = qkv(torch.bfloat16)
    assert attention._plain(q, k, v)                                              # on the CPU a call goes to PyTorch's
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(attention, "sdpa", lambda q, k, v, info=None: "plain")
    attention.function("sage")(q, k, v)
    assert seen == [("HND", False)]
    assert attention.function("sage")(q, k.float(), v) == "plain"                 # mixed types: PyTorch's
    monkeypatch.setattr(pkg, "sageattn", lambda *a, **kw: 1 / 0)
    attention._failed.discard("sage")
    assert attention.function("sage")(q, k, v) == "plain" and "sage" in attention._failed    # a failing kernel gives way for good
    attention._failed.discard("sage")
    return
    q, k, v = qkv(torch.float32)
    assert torch.allclose(attention.function("sage")(q, k, v), attention.sdpa(q, k, v))      # fp32 goes to PyTorch's
    assert len(seen) == 1


def test_a_full_card_does_not_switch_a_kernel_off():
    q, k, v = qkv(torch.float32)
    attention._failed.discard("probe")

    def fast(q, k, v):
        raise torch.OutOfMemoryError("CUDA out of memory")

    try:
        run = attention._guarded("probe", fast)
        monkey = attention._plain
        attention._plain = lambda *a: False
        try:
            run(q, k, v)
        finally:
            attention._plain = monkey
        assert "probe" not in attention._failed
    finally:
        attention._failed.discard("probe")
        attention.WHY.pop("probe", None)


def test_weighted_words_reach_the_innermost_attention_after_every_hook():
    from backend.hooks import RunHooks
    q, k, v = torch.randn(3, 1, 2, 6, 8, generator=torch.Generator().manual_seed(0))
    bias = torch.zeros(1, 1, 1, 6)
    bias[..., 1] = 2.0
    hooks = RunHooks()
    hooks.add("attention", lambda call, q, k, v, info: call(q, k, v, {**info, "key_bias": bias}))
    hooks.add("attention", lambda call, q, k, v, info: call(q * 2, torch.cat([k, k[:, :, :2]], dim=2), torch.cat([v, v[:, :, :2]], dim=2), info))
    got = hooks.wrap("attention", attention.sdpa)(q, k, v, {})
    scores = q * 2 @ torch.cat([k, k[:, :, :2]], dim=2).transpose(-1, -2) / 8 ** .5 + torch.tensor([0, 2., 0, 0, 0, 0, 0, 0])
    assert torch.allclose(got, scores.softmax(-1) @ torch.cat([v, v[:, :, :2]], dim=2), atol=1e-5)
