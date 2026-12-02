import types

import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from engine.modules.compile_model import server


def make(enabled=True):
    blocks = [torch.nn.Linear(2, 2) for _ in range(3)]
    model = types.SimpleNamespace(denoiser=types.SimpleNamespace(blocks=blocks))
    hooks, notes = RunHooks(), []
    run = ModuleRun("compile_model", {"enabled": enabled}, hooks, None, model=model)
    run.note = notes.append
    return run, blocks, hooks, notes


def test_without_a_card_or_triton_the_run_goes_on_and_says_so(monkeypatch):
    monkeypatch.setattr(server, "usable", lambda: "there is no NVIDIA card")
    run, blocks, hooks, notes = make()
    server.load(run)
    assert "not used" in notes[0] and not hooks.points.get("model_call")
    assert not any(getattr(b, "_funui_compiled", False) for b in blocks)


def test_blocks_compile_once_and_come_back_off_when_the_switch_is_off(monkeypatch):
    monkeypatch.setattr(server, "usable", lambda: None)
    monkeypatch.setattr(torch.nn.Module, "compile", lambda self, **kw: None, raising=False)
    run, blocks, _hooks, notes = make()
    server.load(run)
    assert all(b._funui_compiled for b in blocks) and "first steps are slow" in notes[0]
    run2, _b, _h, notes2 = make()
    run2.model.denoiser.blocks = blocks
    server.load(run2)
    assert "compiled already" in notes2[0]
    run3, _b, _h, _n = make(enabled=False)
    run3.model.denoiser.blocks = blocks
    server.load(run3)
    assert not any(b._funui_compiled for b in blocks)


def test_a_compiler_failure_takes_the_compile_off_and_repeats_the_call(monkeypatch):
    monkeypatch.setattr(server, "usable", lambda: None)
    monkeypatch.setattr(torch.nn.Module, "compile", lambda self, **kw: None, raising=False)
    run, blocks, hooks, notes = make()
    server.load(run)
    Bad = type("BackendCompilerFailed", (RuntimeError,), {"__module__": "torch._dynamo.exc"})
    calls = []

    def call(x, s):
        calls.append(1)
        if len(calls) == 1:
            raise Bad("x")
        return "ok"
    assert hooks.wrap("model_call", call)(1, 2) == "ok"
    assert not blocks[0]._funui_compiled and any("compiler failed" in n for n in notes)
