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


class _Part:
    """What the memory manager keeps of a part: the module, and its tensors as they sit at home."""

    def __init__(self, module):
        from backend.memory import _home_copies
        self.module, self.home, self.home_tensors = module, torch.device("cpu"), _home_copies(module)


def test_a_merge_left_in_the_model_is_used_again_for_the_same_files_and_taken_out_for_others():
    import torch.nn as nn
    _lin, layer = _layer(256)
    model = nn.Module()
    model.layer = layer
    part = _Part(model)
    state = {}
    original = layer.weight.clone()

    def run(*keys):
        h = RunHooks()
        h.merge_key.extend(keys)
        h.merges[layer] = [Addition(torch.randn(2, 256), torch.randn(64, 2), 1.0) for _ in keys]
        got = h.merge_in(None, state=state, part=part)
        h.close()
        return got

    assert run(("a", 1.0)) == 1
    merged = layer.weight.clone()
    assert not torch.equal(merged, original)
    assert torch.equal(part.home_tensors[("layer", "b", "weight")], merged)          # the merged weights are what the part goes home with
    assert run(("a", 1.0)) == -1 and torch.equal(layer.weight, merged)               # the same files and strengths: nothing is done again
    assert run(("a", 1.0), ("a", 1.0)) == 1 and not torch.equal(layer.weight, merged)
    assert run(("a", 1.0), ("a", 1.0)) == -1
    assert run(("a", 0.5)) == 1 and not torch.equal(layer.weight, merged)           # another strength: the files' weights come back first, then the new merge
    RunHooks.merge_restore(state)
    assert torch.equal(layer.weight, original) and torch.equal(part.home_tensors[("layer", "b", "weight")], original) and state["layers"] == []


def test_the_merge_survives_the_part_going_home_and_coming_back():
    import torch.nn as nn
    from backend.memory import _restore_home
    _lin, layer = _layer(256)
    model = nn.Module()
    model.layer = layer
    part = _Part(model)
    state = {}
    h = RunHooks()
    h.merge_key.append(("a", 1.0))
    h.merges[layer] = [Addition(torch.randn(2, 256), torch.randn(64, 2), 1.0)]
    h.merge_in(None, state=state, part=part)
    merged = layer.weight.clone()
    layer.weight = torch.zeros_like(merged)                       # on the card, then gone
    assert _restore_home(model, part.home_tensors) and torch.equal(layer.weight, merged)
    h2 = RunHooks()
    h2.merge_key.append(("a", 1.0))
    h2.merges[layer] = [Addition(torch.randn(2, 256), torch.randn(64, 2), 1.0)]
    assert h2.merge_in(None, state=state, part=part) == -1


def test_the_fp4_draft_is_made_again_from_the_merge_and_comes_back_with_the_files_weights():
    import torch.nn as nn
    _lin, layer = _layer(256)
    layer.add_fp4_draft()
    model = nn.Module()
    model.layer = layer
    part = _Part(model)
    state = {}
    before = layer.draft.weight.clone()
    h = RunHooks()
    h.merge_key.append(("a", 1.0))
    h.merges[layer] = [Addition(torch.randn(2, 256) * 3, torch.randn(64, 2) * 3, 1.0)]
    h.merge_in(None, state=state, part=part)
    assert not torch.equal(layer.draft.weight, before)
    assert not torch.equal(part.home_tensors[("layer.draft", "b", "weight")], before)
    RunHooks.merge_restore(state)
    assert torch.equal(layer.draft.weight, before) and torch.equal(part.home_tensors[("layer.draft", "b", "weight")], before)


def test_h3_evicts_the_model_if_a_later_layer_fails_to_merge(monkeypatch):
    from types import SimpleNamespace
    import pytest
    from backend.memory import Memory
    from backend.runner import ModelCache
    from engine.models.h3.server import _place_lora_weights

    memory = Memory("cpu")
    cache = ModelCache(memory)
    model = torch.nn.Module()
    model.a, model.b = _layer(256)[1], _layer(256, seed=2)[1]
    name = cache.add("h3", model, {"dit": model})["dit"]
    hooks = RunHooks()
    hooks.merge_key.append(("A", 1.0))
    for layer in (model.a, model.b):
        hooks.merges[layer] = [Addition(torch.randn(2, 256), torch.randn(64, 2), 1.0)]

    def fail(*args, **kwargs):
        assert model.a.merge_holds()
        raise torch.OutOfMemoryError("second layer")

    monkeypatch.setattr(model.b, "merge_low_rank", fail)
    ctx = SimpleNamespace(cache=cache, memory=memory, device=torch.device("cpu"), hooks=hooks)
    with pytest.raises(torch.OutOfMemoryError, match="second layer"):
        _place_lora_weights(ctx, "h3", name, {})
    assert cache.get("h3") is None and name not in memory.parts
