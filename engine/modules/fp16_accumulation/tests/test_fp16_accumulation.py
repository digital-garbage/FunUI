import types

import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from engine.modules.fp16_accumulation import server


def run_with(monkeypatch, flag, cuda=True, dtype=torch.float16):
    monkeypatch.setattr(server, "switch", lambda: flag)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    hooks, notes = RunHooks(), []
    hooks.state.dtype = dtype
    run = ModuleRun("fp16_accumulation", {"enabled": True}, hooks, None)
    run.note = notes.append
    server.sample(run)
    return hooks, notes


def test_the_flag_is_on_during_a_call_and_back_after_it_even_when_the_call_fails(monkeypatch):
    flag = types.SimpleNamespace(allow_fp16_accumulation=False)
    hooks, _ = run_with(monkeypatch, flag)
    seen = []
    hooks.wrap("model_call", lambda x, s: seen.append(flag.allow_fp16_accumulation) or x)(1, 2)
    assert seen == [True] and flag.allow_fp16_accumulation is False

    def boom(x, s):
        raise RuntimeError("x")
    try:
        hooks.wrap("model_call", boom)(1, 2)
    except RuntimeError:
        pass
    assert flag.allow_fp16_accumulation is False


def test_without_the_switch_or_a_card_the_run_goes_on_and_says_so(monkeypatch):
    for flag, cuda in ((None, True), (types.SimpleNamespace(allow_fp16_accumulation=False), False)):
        hooks, notes = run_with(monkeypatch, flag, cuda)
        assert not hooks.points.get("model_call") and "not used" in notes[0]


def test_a_run_that_is_not_in_fp16_says_the_switch_changes_nothing(monkeypatch):
    hooks, notes = run_with(monkeypatch, types.SimpleNamespace(allow_fp16_accumulation=False), dtype=torch.bfloat16)
    assert not hooks.points.get("model_call") and "fp16" in notes[0]
