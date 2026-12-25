import types

import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from engine.modules.compile_model import server


def make(enabled=True):
    hooks, notes = RunHooks(), []
    run = ModuleRun("compile_model", {"enabled": enabled}, hooks, None)
    run.note = notes.append
    return run, hooks, notes


def test_without_a_card_or_triton_the_run_goes_on_and_says_so(monkeypatch):
    monkeypatch.setattr(server, "usable", lambda: "there is no NVIDIA card")
    run, hooks, notes = make()
    server.load(run)
    assert "not used" in notes[0] and not hooks.points.get("model_call")


def test_the_pieces_compile_once_and_come_back_off_when_the_switch_is_off(monkeypatch):
    from engine.models.h3 import dit
    monkeypatch.setattr(server, "usable", lambda: None)
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: (lambda *a, **k: fn(*a, **k)))
    monkeypatch.setattr(dit, "_funui_originals", None, raising=False)
    originals = {n: getattr(dit, n) for n in server._PIECES}
    run, _h, notes = make()
    server.load(run)
    assert all(getattr(dit, n) is not originals[n] for n in server._PIECES) and "first use" in notes[0]
    run2, _h, notes2 = make()
    server.load(run2)
    assert "compiled already" in notes2[0]
    run3, _h, _n = make(enabled=False)
    server.load(run3)
    assert all(getattr(dit, n) is originals[n] for n in server._PIECES)


def test_a_compiler_failure_takes_the_compile_off_and_repeats_the_call(monkeypatch):
    from engine.models.h3 import dit
    monkeypatch.setattr(server, "usable", lambda: None)
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: fn)
    monkeypatch.setattr(dit, "_funui_originals", None, raising=False)
    run, hooks, notes = make()
    server.load(run)
    Bad = type("BackendCompilerFailed", (RuntimeError,), {"__module__": "torch._dynamo.exc"})
    calls = []

    def call(x, s):
        calls.append(1)
        if len(calls) == 1:
            raise Bad("x")
        return "ok"
    assert hooks.wrap("model_call", call)(1, 2) == "ok"
    assert dit._funui_originals is None and any("compiler failed" in n for n in notes)


def test_a_file_error_raised_inside_the_compiler_counts_as_a_compiler_failure():
    code = compile("def write():\n    raise FileNotFoundError('gone')\n", "/venv/torch/_inductor/codecache.py", "exec")
    scope = {}
    exec(code, scope)
    try:
        scope["write"]()
    except FileNotFoundError as exc:
        assert server.from_compiler(exc)
    try:
        raise FileNotFoundError("elsewhere")
    except FileNotFoundError as exc:
        assert not server.from_compiler(exc)


def test_it_is_offered_only_where_the_model_has_the_pieces():
    from backend.runner import model_families
    from engine.modules import compile_model
    offered = {name for name, (decl, *_rest) in model_families().items() if set(compile_model.REQUIRES) <= set(decl.traits)}
    assert offered == {"h3", "h3_image"}
