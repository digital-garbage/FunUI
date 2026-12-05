import torch

from backend import quant
from backend.hooks import Addition, RunHooks


def _layer(group, i=256, o=64, seed=0):
    torch.manual_seed(seed)
    lin = torch.nn.Linear(i, o, bias=False)
    return lin, quant.int8_rot_from_linear(lin, group=group)


def _beside(layer, change, x):
    h = RunHooks()
    h.additions.add(layer, change)
    try:
        return layer(x)
    finally:
        h.close()


def test_merging_matches_riding_beside_the_layer_and_restore_gives_the_weights_back():
    for group in (256,):
        _lin, layer = _layer(group)
        layer.exact_input = True
        x = torch.randn(5, 256)
        torch.manual_seed(1)
        change = Addition(torch.randn(4, 256) * 0.2, torch.randn(64, 4) * 0.2, 0.7)
        before = layer.weight.clone(), layer.weight_scale.clone()
        beside = _beside(layer, change, x)
        layer.merge_low_rank([(change.down, change.up * change.scale, None)])
        merged = layer(x)
        assert (merged - beside).abs().max() < 0.05 * beside.abs().max()
        assert not torch.equal(layer.weight, before[0])
        layer.restore_merge()
        assert torch.equal(layer.weight, before[0]) and torch.equal(layer.weight_scale, before[1])


def test_rows_only_change_those_rows():
    _lin, layer = _layer(256)
    layer.exact_input = True
    x = torch.randn(3, 256)
    plain = layer(x)
    layer.merge_low_rank([(torch.randn(2, 256), torch.randn(16, 2), (8, 16))])
    out = layer(x)
    assert torch.allclose(out[:, :8], plain[:, :8], atol=0.05) and not torch.allclose(out[:, 8:24], plain[:, 8:24], atol=0.05)
    assert torch.allclose(out[:, 24:], plain[:, 24:], atol=0.05)


def test_the_run_folds_what_it_can_and_the_end_of_the_run_undoes_it():
    _lin, layer = _layer(256)
    other = torch.nn.Linear(256, 8)
    h = RunHooks()
    change = Addition(torch.randn(2, 256), torch.randn(64, 2), 1.0)
    h.merges[layer] = [change]
    h.merges[other] = [Addition(torch.randn(2, 256), torch.randn(8, 2), 1.0)]
    original = layer.weight.clone()
    assert h.merge_in(None) == 1
    assert len(h.additions) == 1                          # the plain layer keeps its hook
    assert not torch.equal(layer.weight, original)
    h.close()
    assert torch.equal(layer.weight, original) and len(h.additions) == 0


def test_without_room_everything_rides_beside_the_layers():
    _lin, layer = _layer(256)
    h = RunHooks()
    h.merges[layer] = [Addition(torch.randn(2, 256), torch.randn(64, 2), 1.0)]
    original = layer.weight.clone()
    assert h.merge_in(None, room=False) == 0
    assert torch.equal(layer.weight, original) and len(h.additions) == 1
    h.close()
