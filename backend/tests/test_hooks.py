"""Hook points chain, belong to one run, and a plan's modules run at their stations or the job says why not."""

import pytest

torch = pytest.importorskip("torch")

from backend.hooks import RunHooks
from backend.jobs import JobFailed
from backend.modules import Stations


def test_wrappers_chain_first_registered_outermost():
    h, seen = RunHooks(), []
    h.add("model_call", lambda call, x: (seen.append("a"), call(x + 1))[1])
    h.add("model_call", lambda call, x: (seen.append("b"), call(x * 10))[1])
    assert h.wrap("model_call", lambda x: x)(1) == 20 and seen == ["a", "b"]


def test_no_hook_leaves_the_call_as_it_is():
    f = lambda x: x
    assert RunHooks().wrap("loop", f) is f


def test_block_hooks_see_their_number():
    h = RunHooks()
    h.add("block", lambda call, i, x: call(x) + i)
    h.add("block", lambda call, i, x: call(x) * 2, block=3)
    assert h.wrap_block(3, lambda x: x)(1) == 5 and h.wrap_block(0, lambda x: x)(1) == 1


def test_schedule_and_steps_run_in_order_and_state_follows():
    h = RunHooks()
    h.add("schedule", lambda s: s[1:])
    h.add("step_before", lambda i, s, x: x + 1)
    assert h.schedule(torch.tensor([3.0, 2.0, 0.0])).tolist() == [2.0, 0.0]
    d = h.stepper(before=lambda i, s, x: None)
    x = torch.zeros(1)
    for hook in d["step_before"]:
        x = hook(4, torch.tensor(2.0), x) if hook(4, torch.tensor(2.0), x) is not None else x
    assert h.state.step == 4 and float(x) == 1.0


def test_unknown_point_is_refused_and_close_clears():
    h = RunHooks()
    with pytest.raises(ValueError):
        h.add("whenever", lambda: None)
    h.add("step_after", lambda *a: None)
    h.close()
    assert not h.has("step_after")


def test_a_module_not_on_the_server_is_named():
    with pytest.raises(LookupError):
        Stations({"plan": [{"station": "load", "module": "nope"}]}, {})


def test_a_module_error_becomes_a_job_error_naming_it(monkeypatch):
    import types
    import sys
    from shared.contract import validate
    decl = validate({"contract": 2, "id": "boom", "title": "Boom", "side": "server", "station": "load"})
    server = types.ModuleType("fake_boom.server")

    def load(run):
        raise ValueError("the file is not a LoRA")
    server.load = load
    monkeypatch.setitem(sys.modules, "fake_boom", types.ModuleType("fake_boom"))
    monkeypatch.setitem(sys.modules, "fake_boom.server", server)
    st = Stations({"plan": [{"station": "load", "module": "boom"}], "settings": {"boom": {}}}, {"boom": (decl, "fake_boom")})
    with pytest.raises(JobFailed) as err:
        st.join("load", None, RunHooks(), model=None)
    assert err.value.module == "boom" and err.value.stage == "load" and "not a LoRA" in err.value.reason


def test_a_low_rank_addition_adds_scale_times_up_down_x_and_rows_land_in_place():
    from backend.hooks import Addition, WeightAdditions
    torch.manual_seed(0)
    layer = torch.nn.Linear(8, 12, bias=False)
    x = torch.randn(3, 8)
    base = layer(x).detach()
    down, up = torch.randn(2, 8), torch.randn(12, 2)
    adds = WeightAdditions()
    adds.add(layer, Addition(down, up, 0.5))
    with torch.no_grad():
        assert torch.allclose(layer(x), base + 0.5 * (x @ down.T @ up.T), atol=1e-5)
    adds.detach()
    part = torch.nn.Linear(8, 12, bias=False)
    with torch.no_grad():
        want = part(x).clone()
    adds.add(part, Addition(down, up[:4], 2.0, rows=(4, 4)))
    with torch.no_grad():
        want[:, 4:8] += 2.0 * (x @ down.T @ up[:4].T)
        assert torch.allclose(part(x), want, atol=1e-5)
    adds.detach()


def test_a_hook_on_the_second_mlp_layer_keeps_the_fused_swiglu_path_out_of_the_way():
    from engine.models.h3 import dit
    mlp = dit.MLP(8, 4)
    called = []
    mlp.fc2.forward_swiglu = lambda h: called.append(1) or h[..., :4].new_zeros(h.shape[:-1] + (8,))
    x = torch.randn(2, 8)
    mlp(x)
    assert called                                           # no hook: the fused entry is used
    called.clear()
    mlp.fc2.register_forward_hook(lambda m, a, o: o + 1)
    out = mlp(x)
    assert not called and out.shape == (2, 8)



def test_reference_row_lora_on_one_part_of_a_fused_qkv_layer_adds_to_its_own_columns_only():
    """A CodecOPSD LoRA of q alone on H3's fused q/k/v layer: only the named rows of the sequence, and only q's columns."""
    import torch
    from backend.hooks import Addition, RowSpan, _make_hook
    torch.manual_seed(0)
    layer = torch.nn.Linear(4, 12, bias=False)
    span = RowSpan()
    span.start, span.end = 1, 3
    down, up = torch.randn(2, 4), torch.randn(4, 2)
    add = Addition(down=down, up=up, scale=1.0, rows=(4, 4), seq=span)
    layer.register_forward_hook(_make_hook(layer, [add]))
    x = torch.randn(5, 4)                                 # H3: [rows, features]
    with torch.no_grad():
        got, plain = layer(x), x @ layer.weight.T
        want = plain.clone()
        want[1:3, 4:8] += x[1:3] @ down.T @ up.T
    assert torch.allclose(got, want, atol=1e-5)


@pytest.mark.parametrize("error", [RuntimeError("size mismatch"), KeyError("weight")])
def test_any_crash_of_a_module_is_named_after_it(monkeypatch, error):
    import types
    import sys
    from shared.contract import validate
    decl = validate({"contract": 2, "id": "crash", "title": "Crash", "side": "server", "station": "load"})
    server = types.ModuleType("fake_crash.server")

    def load(run):
        raise error
    server.load = load
    monkeypatch.setitem(sys.modules, "fake_crash", types.ModuleType("fake_crash"))
    monkeypatch.setitem(sys.modules, "fake_crash.server", server)
    st = Stations({"plan": [{"station": "load", "module": "crash"}], "settings": {"crash": {}}}, {"crash": (decl, "fake_crash")})
    with pytest.raises(JobFailed) as err:
        st.join("load", None, RunHooks(), model=None)
    assert err.value.module == "crash" and err.value.reason


def test_a_module_that_says_it_is_idle_is_not_counted_as_unreached():
    from shared.contract import validate
    decl = validate({"contract": 2, "id": "quiet", "title": "Quiet", "side": "server", "station": "post"})
    # built by hand: one step that never ran, with and without an idle test
    class Fake(Stations):
        def __init__(self):
            self.steps = [("post", "quiet", None, {})]
            self.done = []
            self.idle = {}
    fake = Fake()
    assert fake.unreached() == ["post:quiet"]
    fake.idle = {"quiet": lambda settings: True}
    assert fake.unreached() == []


def test_the_access_key_is_not_kept_in_the_log_file(tmp_path, monkeypatch):
    import sys
    from backend import logfile
    out, err = sys.stdout, sys.stderr
    try:
        path = logfile.install(tmp_path)
        print("Open it on this computer with: http://127.0.0.1:8190/fun/?key=SECRETKEY123", flush=True)
    finally:
        sys.stdout, sys.stderr = out, err
    assert "SECRETKEY123" not in path.read_text(encoding="utf-8") and "?key=" in path.read_text(encoding="utf-8")
