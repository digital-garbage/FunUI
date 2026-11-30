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
