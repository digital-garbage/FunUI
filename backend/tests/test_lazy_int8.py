"""A float layer becomes int8 once the run knows its changes: from the file's weight, in place, with no earlier weight kept."""
import torch
import torch.nn as nn

from backend import quant
from backend.hooks import Addition, RunHooks


def _model(n=2, i=256, o=64):
    torch.manual_seed(0)
    m = nn.Module()
    for k in range(n):
        setattr(m, f"l{k}", nn.Linear(i, o, bias=True))
    return m


def test_a_lazy_layer_runs_as_the_plain_layer_until_it_becomes_int8():
    m = _model()
    x = torch.randn(3, 256)
    want = m.l0(x)
    quant.to_int8_rot(m, ["l0", "l1"], 256, lazy=True)
    assert isinstance(m.l0, quant.LazyInt8Linear)
    assert torch.equal(m.l0(x), want)


def test_becoming_int8_keeps_the_layer_object_and_its_hooks_and_matches_the_eager_conversion():
    m = _model()
    x = torch.randn(3, 256)
    eager = quant.int8_rot_from_linear(m.l0)
    layer = m.l0
    seen = []
    layer.register_forward_hook(lambda mod, a, out: seen.append(1))
    quant.to_int8_rot(m, ["l0"], 256, lazy=True)
    assert m.l0 is layer
    layer.become((), None)
    assert isinstance(layer, quant.Int8RotLinear) and m.l0 is layer
    assert torch.equal(layer.weight, eager.weight) and torch.equal(layer.weight_scale, eager.weight_scale)
    layer(x)
    assert seen, "the hook placed before the change still runs"
    assert layer.weight.dtype == torch.int8 and "weight" not in layer._parameters


def test_changes_are_folded_in_float_before_rounding_and_other_changes_rebuild_from_the_file_weight():
    m = _model()
    original = m.l0.weight.detach().clone()
    down, up = torch.randn(2, 256), torch.randn(64, 2)
    quant.to_int8_rot(m, ["l0"], 256, lazy=True)
    layer = m.l0
    layer.become([(down, up, None)], None)
    ref = nn.Linear(256, 64, bias=True)
    ref.weight.data = original + up @ down
    want = quant.int8_rot_from_linear(ref)
    assert torch.equal(layer.weight, want.weight)
    layer.rebuild([], None)
    plain = quant.int8_rot_from_linear(_model().l0)
    assert torch.equal(layer.weight, plain.weight), "back to the file's weight without any copy of it having been kept"


def test_the_run_folds_into_lazy_layers_and_the_part_is_taken_again():
    m = _model()
    quant.to_int8_rot(m, ["l0", "l1"], 256, lazy=True)
    part = type("P", (), {})()
    from backend.memory import _home_copies, size_of
    part.module, part.home, part.home_tensors, part.bytes = m, torch.device("cpu"), _home_copies(m), size_of(m)
    state = {}
    h = RunHooks()
    h.merge_key.append(("a", 1.0))
    h.merges[m.l0] = [Addition(torch.randn(2, 256), torch.randn(64, 2), 1.0)]
    assert h.merge_in(None, state=state, part=part) == 1
    assert isinstance(m.l0, quant.Int8RotLinear) and isinstance(m.l1, quant.LazyInt8Linear)
    h.close()
    merged = m.l0.weight.clone()
    h2 = RunHooks()
    h2.merge_key.append(("a", 0.5))
    h2.merges[m.l0] = [Addition(torch.randn(2, 256), torch.randn(64, 2), 0.5)]
    assert h2.merge_in(None, state=state, part=part) == 1 and not torch.equal(m.l0.weight, merged)
    RunHooks.merge_restore(state)
    assert torch.equal(m.l0.weight, quant.int8_rot_from_linear(_model().l0).weight)


def test_the_fp4_draft_is_made_with_the_weight():
    m = _model(1, 256, 64)
    quant.to_int8_rot(m, ["l0"], 256, lazy=True)
    m.l0.draft_wanted = True
    try:
        m.l0.become((), None)
    except Exception as exc:  # noqa: BLE001 -- no FP4 support on this machine
        import pytest
        pytest.skip(f"fp4 packing not available here: {exc}")
    assert m.l0.draft is not None



def test_the_card_becomes_a_parts_home_and_gives_it_back_only_when_the_room_is_needed():
    from backend.memory import Memory
    mem = Memory("cpu", reserve_bytes=0, free_bytes=lambda d: free["v"])
    free = {"v": 10 ** 12}
    a, b = _model(), _model()
    pa, pb = mem.register("a", a), mem.register("b", b)
    mem.settle("a")
    assert pa.settled and pa.on_device and pa.home == mem.device
    mem.release("a")                                           # sending it home does nothing: the card is its home
    assert pa.on_device and pa.settled
    free["v"] = 0                                              # another part needs the room: now it goes back to the host
    mem._make_room(1, keep="b")
    assert not pa.settled and not pa.on_device and pa.home == mem.home


def test_a_clip_tool_gets_room_by_a_settled_part_going_home_only_when_short():
    from backend.memory import Memory
    free = {"v": 10 ** 12}
    mem = Memory("cpu", reserve_bytes=0, free_bytes=lambda d: free["v"])
    part = mem.register("a", _model())
    mem.settle("a")
    mem.room_for_outside(10)
    assert part.settled, "room enough: it stays"
    free["v"] = 0
    mem.room_for_outside(10)
    assert not part.settled and part.home == mem.home
