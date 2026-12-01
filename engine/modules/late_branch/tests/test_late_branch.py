"""Late-branch guidance on a tiny H3: the push changes the picture, the weak copy only runs the tail, and the client draws from ratings."""

import numpy as np
import pytest
import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import steppers
from client import learning, taste
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.late_branch import client as part, server


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(taste, "ROOT", tmp_path / "taste")


def generate(learned, blocks=6, steps=4):
    model = tiny_h3(blocks=blocks)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])]
    hooks, caps, counted = RunHooks(), {}, []
    run = ModuleRun("late_branch", {}, hooks, None, model=model, learned=learned, captures=caps)
    server.sample(run)
    hooks.add("block", lambda inner, i, x: (counted.append(i), inner(x))[1])          # innermost: counts the blocks that really ran
    hooks.state.steps = steps
    out = model.denoise(cond, shapes, 3, torch.linspace(1.0, 0.0, steps + 1), steppers.STEPPERS["euler"], hooks.stepper(),
                        torch.device("cpu"), wrap=hooks.wrap, state=hooks.state, run_hooks=hooks)
    return out[0], counted, caps.get("late_branch", {}), run


def test_the_push_changes_the_picture_and_the_weak_copy_runs_only_the_tail():
    plain, _, _, _ = generate({"w": 0.0, "branch": 4, "learn": False})
    pushed, counted, _, run = generate({"w": 1.0, "branch": 4, "learn": False})
    assert not torch.allclose(plain, pushed) and "3 step(s)" in run.notes[-1]              # the last step runs no weak copy
    assert len(counted) == 4 * 6 + 3 * (6 - 4 - 1)


def test_a_learned_run_reports_its_effect_and_a_bad_branch_is_refused():
    _, _, caps, _ = generate({"w": 0.5, "branch": 3, "learn": True})
    assert float(learning.decode_array(caps["e"])) > 0
    with pytest.raises(ValueError):
        generate({"w": 0.5, "branch": 9, "learn": False})
    with pytest.raises(ValueError):
        server.sample(ModuleRun("late_branch", {}, RunHooks(), None))


def test_the_client_tries_a_value_near_what_the_ratings_pulled_the_centre_to():
    run = learning.PrepareRun("late_branch", {"mode": "manual", "strength": 0.8, "block": 40}, None)
    assert part.prepare(run) == ({"w": 0.8, "branch": 40, "learn": False}, {})
    with pytest.raises(LookupError):
        part.prepare(learning.PrepareRun("late_branch", {"mode": "learned"}, None))
    for i in range(4):                                         # four likes of a strong push pull the centre up
        taste.capture("fox", part.KIND, {"v": np.array(1.2, np.float32), "b": np.array(43)}, prompt_id=f"p{i}")
        taste.rate(f"p{i}", "liked")
    got, cap = part.prepare(learning.PrepareRun("late_branch", {"mode": "learned"}, taste.Handle("fox")))
    assert got["learn"] and 0.0 <= got["w"] <= 1.5 and float(cap["v"]) == pytest.approx(got["w"], abs=1e-5) and int(cap["b"]) == 43
    assert part.DIAL.centre([(1.2, 1.0, None)] * 4) > 0.9
