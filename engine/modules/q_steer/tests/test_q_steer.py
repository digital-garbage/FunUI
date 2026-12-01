import numpy as np
import pytest
import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import steppers
from client import learning, taste
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.q_steer import client as part, server


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(taste, "ROOT", tmp_path / "taste")


def generate(learned, settings, blocks=4, steps=3):
    model = tiny_h3(blocks=blocks)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])]
    hooks, caps = RunHooks(), {}
    run = ModuleRun("q_steer", settings, hooks, None, model=model, learned=learned, captures=caps)
    server.sample(run)
    hooks.state.steps = steps
    out = model.denoise(cond, shapes, 3, torch.linspace(1.0, 0.0, steps + 1), steppers.STEPPERS["euler"], hooks.stepper(), torch.device("cpu"),
                        wrap=hooks.wrap, state=hooks.state, run_hooks=hooks)
    return out[0], caps.get("q_steer", {}), run


def test_rotation_inverse_restores_the_rows():
    rows = torch.randn(2, 5, 8)
    ang = torch.randn(5, 3)
    c, s = torch.cos(ang), torch.sin(ang)
    assert torch.allclose(server.rotate(server.rotate(rows, c, s), c, s, inverse=True), rows, atol=1e-5)


def test_queries_are_recorded_and_ratings_steer_the_named_blocks():
    plain, caps, run = generate({"dirs": {}, "steer": [1, 2]}, {"strength": 1.0})
    assert set(caps) == {str(b) for b in range(4)}
    width = learning.decode_array(caps["1"]).shape[0]
    rng = np.random.default_rng(0)
    for i in range(6):
        liked = i % 2 == 0
        rows = {str(b): (rng.standard_normal(width) * 0.1 + (1.0 if liked else -1.0)).astype(np.float16) for b in range(4)}
        taste.capture("fox", part.KIND, rows, prompt_id=f"p{i}")
        taste.rate(f"p{i}", "liked" if liked else "disliked")
    learned, _ = part.prepare(learning.PrepareRun("q_steer", {"blocks": "1-2", "strength": 1.0}, taste.Handle("fox")))
    assert sorted(learned["dirs"]) == ["1", "2"]
    steered, _, run2 = generate(learned, {"strength": 1.0})
    assert not torch.allclose(plain, steered) and "pushed [1, 2]" in run2.notes[-1]
    zero, _, _ = generate(learned, {"strength": 0.0})
    assert torch.allclose(plain, zero)
    with pytest.raises(ValueError):
        server.sample(ModuleRun("q_steer", {}, RunHooks(), None))
    with pytest.raises(LookupError):
        part.prepare(learning.PrepareRun("q_steer", {}, None))
