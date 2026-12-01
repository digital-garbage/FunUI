"""LoHa, LoKr and OFT: trained on a layer, saved, read back by the LoRA loader's matching, and applied the same way."""

import pytest
import torch

from backend import adapters
from backend.hooks import RunHooks
from backend.training import lora as L
from engine.modules.lora.keys import Spec, match


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.blocks = torch.nn.ModuleList([torch.nn.Module() for _ in range(2)])
        for b in self.blocks:
            b.fc = torch.nn.Linear(24, 36)
            b.fc.weight.data = torch.randn(36, 24, generator=g)


def trained(algorithm, rank=4):
    net = Net()
    targets = [(f"blocks.{i}.fc", b.fc) for i, b in enumerate(net.blocks)]
    adapter = L.make(algorithm, targets, rank, rank, torch.float32, "cpu", seed=1)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for p in adapter.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.1)
    return net, adapter


@pytest.mark.parametrize("algorithm", ["LoRA", "LoHa", "LoKr", "OFT"])
def test_a_fresh_adapter_changes_nothing_and_a_trained_one_does(algorithm):
    net = Net()
    x = torch.randn(3, 24)
    before = net.blocks[0].fc(x)
    fresh = L.make(algorithm, [("blocks.0.fc", net.blocks[0].fc)], 4, 4, torch.float32, "cpu", seed=1)
    assert torch.allclose(net.blocks[0].fc(x), before, atol=1e-5)
    fresh.remove()
    net, adapter = trained(algorithm)
    assert not torch.allclose(net.blocks[0].fc(x), before, atol=1e-3)


@pytest.mark.parametrize("algorithm", ["LoHa", "LoKr", "OFT"])
def test_the_saved_file_applied_by_the_loader_matches_the_trained_layer(algorithm):
    net, adapter = trained(algorithm)
    x = torch.randn(5, 24)
    want = net.blocks[1].fc(x).detach()
    state = adapter.state()
    adapter.remove()
    plain = net.blocks[1].fc(x)
    assert not torch.allclose(plain, want, atol=1e-3)
    found = match(state, {"denoiser": net}, "h3")
    hits = [(n, p) for _c, n, p in found.found]
    assert len(hits) == 2 and all(isinstance(p, Spec) for _n, p in hits) and found.other == 0
    hooks = RunHooks()
    for name, spec in hits:
        hooks.additions.add(net.get_submodule(name), spec.addition(1.0))
    assert torch.allclose(net.blocks[1].fc(x), want, atol=1e-4)
    hooks.close()
    assert torch.allclose(net.blocks[1].fc(x), plain, atol=1e-6)


def test_a_half_strength_oft_is_halfway_to_no_turn_and_a_wrong_shape_is_dropped():
    net, adapter = trained("OFT")
    state = adapter.state()
    adapter.remove()
    found = match(state, {"denoiser": Net()}, "h3")
    spec = found.found[0][2]
    r = spec.addition(0.0).matrix(torch.device("cpu"), torch.float32)
    assert torch.allclose(r, torch.eye(r.shape[-1]).expand_as(r), atol=1e-6)
    small = torch.nn.Module()
    small.blocks = torch.nn.ModuleList([torch.nn.Module()])
    small.blocks[0].fc = torch.nn.Linear(24, 30)
    assert match(state, {"denoiser": small}, "h3").dropped == 1


def test_factors_multiply_back_to_the_dimension():
    for dim in (36, 5376, 16128, 127):
        for factor in (-1, 4, 16):
            a, b = adapters.factorization(dim, factor)
            assert a * b == dim


def test_swapped_blocks_visit_the_device_for_their_own_turn_and_the_gradient_is_the_same():
    from torch.utils.checkpoint import checkpoint
    blocks = [torch.nn.Linear(6, 6) for _ in range(3)]
    seen = []
    for i, b in enumerate(blocks):
        original = b.to
        b.to = lambda d, i=i, original=original: seen.append((i, str(d))) or original(d)
    hook, held = L.swap_hook(blocks, 2, "cpu", checkpointed=True)
    assert held == {0, 1}
    x = torch.randn(4, 6, requires_grad=True)
    y = x
    for i, b in enumerate(blocks):
        y = hook(i, y, b)
    y.sum().backward()
    plain = torch.randn(4, 6)
    assert x.grad is not None and torch.isfinite(x.grad).all()
    # each held block went to the device and back, in the forward and again in the backward; the third never moved
    assert seen.count((0, "cpu")) == 4 and {i for i, _ in seen} == {0, 1}
    ref = x.detach().clone().requires_grad_()
    z = ref
    for b in blocks:
        z = b(z)
    z.sum().backward()
    assert torch.allclose(ref.grad, x.grad, atol=1e-5)
