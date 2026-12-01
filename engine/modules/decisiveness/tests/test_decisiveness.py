import math

import numpy as np
import pytest
import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from client import learning, taste
from engine.modules.decisiveness import client as part, server


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(taste, "ROOT", tmp_path / "taste")


def run_with(learned, steps=6):
    hooks, caps = RunHooks(), {}
    run = ModuleRun("decisiveness", {}, hooks, None, learned=learned, captures=caps)
    server.sample(run)
    sigmas = hooks.schedule(torch.linspace(1.0, 0.0, steps + 1))
    hooks.state.steps = steps
    x, answer = torch.randn(1, 4, 2, 4, 4), torch.randn(1, 4, 2, 4, 4)
    outs = []
    for i in range(steps):
        hooks.state.step = i
        outs.append(hooks.wrap("model_call", lambda x, s: answer)(x, sigmas[i]))
    return outs, answer, caps.get("decisiveness", {}), run


def test_k_one_is_off_and_a_manual_k_edits_all_but_the_last_step():
    outs, answer, _, _ = run_with({"mode": "manual", "level": 0.0})
    assert all(torch.equal(o, answer) for o in outs)
    outs, answer, caps, run = run_with({"mode": "manual", "level": 10.0})
    assert torch.equal(outs[-1], answer) and not torch.equal(outs[1], answer) and not caps


def test_a_learned_run_keeps_what_it_tried_and_learns_toward_liked_values():
    outs, answer, caps, run = run_with({"mode": "learned", "history": [[0.3, 1.0, 6]] * 4, "frozen": True})
    assert float(learning.decode_array(caps["logk"])) == pytest.approx(server.learned_logk([(0.3, 1.0)] * 4), abs=1e-5)
    assert int(learning.decode_array(caps["steps"])) == 6
    outs, answer, caps, _ = run_with({"mode": "learned", "history": [[0.3, 1.0, 12]] * 4, "frozen": True})
    assert not caps                                              # ratings made at another length are not used: k = 1, off


def test_the_client_sends_the_rated_history_and_refuses_without_a_key():
    with pytest.raises(LookupError):
        part.prepare(learning.PrepareRun("decisiveness", {"mode": "learned"}, None))
    taste.capture("fox", part.KIND, {"logk": np.array(0.2, np.float32), "steps": np.array(6)}, prompt_id="p1")
    taste.rate("p1", "liked")
    got, cap = part.prepare(learning.PrepareRun("decisiveness", {"mode": "learned"}, taste.Handle("fox")))
    assert got["history"] == [[pytest.approx(0.2, abs=1e-6), 1.0, 6]] and cap == {}
