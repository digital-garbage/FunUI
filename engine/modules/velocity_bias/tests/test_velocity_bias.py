import numpy as np
import pytest
import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import steppers
from client import learning, taste
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.velocity_bias import client as part, server


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(taste, "ROOT", tmp_path / "taste")


def test_only_the_step_near_ninety_percent_is_the_structure_step_and_a_rotation_keeps_the_size():
    sigmas = torch.linspace(1.0, 0.0, 11)
    assert [i for i in range(10) if server.structure_step(sigmas, i)] == [1]
    assert not any(server.structure_step(torch.tensor([1.0, 0.2, 0.0]), i) for i in range(2))
    x = torch.randn(1, 8, 3, 6, 6)
    out = server.rotate(x, torch.randn(1, 8, 3, 6, 6), 1.0, 0.9)
    assert torch.allclose(out.norm(), x.norm(), rtol=1e-4) and not torch.allclose(out, x)


def generate(learned, settings, steps=10):
    model = tiny_h3(blocks=3)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])]
    hooks, caps = RunHooks(), {}
    run = ModuleRun("x", settings, hooks, None, model=model, learned=learned, captures=caps, values={"prompt": cond.embeds})
    server.sample(run)
    sigmas = hooks.schedule(torch.linspace(1.0, 0.0, steps + 1))
    hooks.state.steps = steps
    out = model.denoise(cond, shapes, 3, sigmas, steppers.STEPPERS["euler"], hooks.stepper(), torch.device("cpu"),
                        wrap=hooks.wrap, state=hooks.state, run_hooks=hooks)
    return out[0], caps.get("x", {}), run


def test_a_run_banks_its_motion_and_a_liked_one_biases_the_next_of_the_same_size():
    plain, caps, run = generate({"liked": []}, {"strength": 1.0})
    v = learning.decode_array(caps["v"])
    assert v.shape == (8, 3, 6, 6) and "nothing liked" in run.notes[-1]
    taste.capture("fox", part.KIND, {"v": v, "sig": learning.decode_array(caps["sig"])}, prompt_id="p1", keep=part.KEEP, only="liked", mixed=True)
    taste.rate("p1", "liked")
    learned, _ = part.prepare(learning.PrepareRun("velocity_bias", {}, taste.Handle("fox")))
    assert len(learned["liked"]) == 1
    biased, _, run2 = generate(learned, {"strength": 1.0})
    assert not torch.allclose(plain, biased) and "applied: the average of 1" in run2.notes[-1]
    with pytest.raises(ValueError):
        server.sample(ModuleRun("velocity_bias", {}, RunHooks(), None))


def test_an_oversize_capture_is_left_out_with_a_note_and_only_liked_clips_are_banked():
    import numpy as np
    caps = {}
    run = ModuleRun("x", {}, RunHooks(), None, captures=caps)
    run.capture("big", torch.zeros(20 << 20, dtype=torch.uint8))
    run.capture("small", torch.zeros(4))
    assert "big" not in caps.get("x", {}) and "small" in caps["x"] and "big not kept" in run.notes[-1]
    pending = {"key": "fox", "kinds": {"velocity_bias": (part.KIND, {}, {"keep": part.KEEP, "mixed": part.MIXED, "only": part.ONLY})}, "prompt": ""}
    learning.finish("job1", pending, {"captures": {"velocity_bias": {"v": {"dtype": "<f2", "shape": [2], "data": "AAAAAA=="}}}})
    assert taste.rate("job1", "disliked")["recorded"] == [] and taste.counts("fox", part.KIND) == (0, 0)
