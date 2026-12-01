"""Taste guidance and Early taste guidance: rows go from the client, a judge is trained on the server, the run steers and keeps its fingerprint."""

import numpy as np
import pytest
import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import judge as J, steppers
from client import learning, taste
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.output_guidance import client as final_client, server as final
from engine.modules.trajectory_guidance import client as early_client, server as early


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(taste, "ROOT", tmp_path / "taste")


def rate_rows(kind, names, n=12):
    rng = np.random.default_rng(0)
    for i in range(n):
        liked = i % 2 == 0
        base = np.where(np.arange(512) < 256, 1.0 if liked else -1.0, 0.0).astype(np.float32)
        taste.capture("fox", kind, {name: base + 0.1 * rng.standard_normal(512).astype(np.float32) for name in names}, prompt_id=f"p{i}")
        taste.rate(f"p{i}", "liked" if liked else "disliked")


def generate(module, learned, settings=None, steps=4):
    model = tiny_h3(blocks=4)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])]
    hooks, caps = RunHooks(), {}
    run = ModuleRun("x", settings or {"strength": 0.1}, hooks, None, model=model, learned=learned, captures=caps)
    module.sample(run)
    hooks.state.steps = steps
    out = model.denoise(cond, shapes, 3, torch.linspace(1.0, 0.0, steps + 1), steppers.STEPPERS["euler"], hooks.stepper(),
                        torch.device("cpu"), wrap=hooks.wrap, state=hooks.state, run_hooks=hooks)
    return out[0], caps.get("x", {}), run


def test_the_judge_trains_from_packed_rows_and_ranks_the_liked_side_higher():
    rate_rows(final_client.KIND, ["final"])
    packed = learning.pack_judge_rows(taste.load("fox", final_client.KIND)["rows"], ["final"])["final"]
    judge = J.judge_from(packed)
    like, dislike = torch.where(torch.arange(512) < 256, 1.0, 0.0), torch.where(torch.arange(512) < 256, -1.0, 0.0)
    with torch.no_grad():
        score = lambda v: float(sum(net(v.unsqueeze(0)) for net in judge.nets))      # noqa: E731
    assert score(like) > score(dislike)
    assert J.judge_from(packed) is judge                       # the same rows: no second training


def test_a_run_without_enough_rows_learns_and_keeps_its_fingerprint():
    plain, caps, run = generate(final, {"judge": {}})
    assert caps["final"]["shape"] == [512] and "learning" in run.notes[-1]
    with pytest.raises(ValueError):
        final.sample(ModuleRun("x", {}, RunHooks(), None))


def test_taste_guidance_steers_once_rated_clips_exist():
    rate_rows(final_client.KIND, ["final"])
    run = learning.PrepareRun("output_guidance", {}, taste.Handle("fox"))
    learned, _ = final_client.prepare(run)
    plain, _, _ = generate(final, {"judge": {}})
    steered, _, run = generate(final, learned, {"strength": 0.2})
    assert not torch.allclose(plain, steered) and "steered" in run.notes[-1]


def test_early_guidance_has_one_fingerprint_per_quarter_and_steers_its_own():
    rate_rows(early_client.KIND, [f"q{q}" for q in range(4)])
    learned, _ = early_client.prepare(learning.PrepareRun("trajectory_guidance", {}, taste.Handle("fox")))
    plain, caps, _ = generate(early, {"judge": {}}, steps=8)
    assert set(caps) == {"q0", "q1", "q2", "q3"}
    steered, _, run = generate(early, learned, {"strength": 0.2}, steps=8)
    assert not torch.allclose(plain, steered) and "quarter(s) 1, 2, 3, 4" in run.notes[-1]
