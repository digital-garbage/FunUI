import numpy as np
import pytest
import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import steppers
from client import learning, taste
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.reins import client as part, server


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(taste, "ROOT", tmp_path / "taste")


def generate(learned, settings, blocks=6, steps=3):
    model = tiny_h3(blocks=blocks)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])]
    hooks, caps = RunHooks(), {}
    run = ModuleRun("reins", settings, hooks, None, model=model, learned=learned, captures=caps)
    server.sample(run)
    hooks.state.steps = steps
    out = model.denoise(cond, shapes, 3, torch.linspace(1.0, 0.0, steps + 1), steppers.STEPPERS["euler"], hooks.stepper(), torch.device("cpu"),
                        wrap=hooks.wrap, state=hooks.state, run_hooks=hooks)
    return out[0], caps.get("reins", {}), run


def test_every_block_is_recorded_and_ratings_give_a_direction_that_pushes_the_named_blocks():
    plain, caps, run = generate({"dirs": {}, "steer": [2, 3]}, {"strength": 0.5})
    assert set(caps) == {str(b) for b in range(6)} and learning.decode_array(caps["2"]).shape[0] > 0
    width = learning.decode_array(caps["2"]).shape[0]
    rng = np.random.default_rng(0)
    for i in range(6):
        liked = i % 2 == 0
        rows = {str(b): (rng.standard_normal(width) * 0.1 + (1.0 if liked else -1.0)).astype(np.float16) for b in range(6)}
        taste.capture("fox", part.KIND, rows, prompt_id=f"p{i}")
        taste.rate(f"p{i}", "liked" if liked else "disliked")
    learned, _ = part.prepare(learning.PrepareRun("reins", {"blocks": "2-3", "strength": 0.5}, taste.Handle("fox")))
    assert sorted(learned["dirs"]) == ["2", "3"]
    steered, caps2, run2 = generate(learned, {"strength": 0.5})
    assert not torch.allclose(plain, steered) and "pushed [2, 3]" in run2.notes[-1]
    zero, _, run0 = generate(learned, {"strength": 0.0})
    assert torch.allclose(plain, zero)
    with pytest.raises(ValueError):
        server.sample(ModuleRun("reins", {}, RunHooks(), None))
    with pytest.raises(LookupError):
        part.prepare(learning.PrepareRun("reins", {}, None))
