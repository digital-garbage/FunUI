import math
import random

import numpy as np
import pytest
import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import steppers
from client import learning, taste
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.shot_memory import client as part, server


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(taste, "ROOT", tmp_path / "taste")


def test_the_coarse_part_has_unit_variance_and_replacing_it_keeps_the_fine_part():
    video = torch.randn(1, 8, 4, 16, 16, generator=torch.Generator().manual_seed(0))
    own = server.coarse_of(video)
    assert own.shape == (8, 4, 4) and 0.5 < own.std() < 1.6
    other = torch.randn(8, 4, 4)
    out = server.with_coarse(video, other)
    assert torch.allclose(server.coarse_of(out), other, atol=1e-4)
    fine = lambda v: v - server.with_coarse(v, torch.zeros(8, 4, 4)) * 0                       # noqa: E731
    assert not torch.equal(out, video) and fine(out).shape == video.shape
    assert server.coarse_of(torch.randn(1, 8, 4, 6, 6)) is None


def generate(learned, seed_noise=None):
    model = tiny_h3(blocks=3)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 16, 16]), torch.Size([1, 6, 2, 5])]
    hooks, caps = RunHooks(), {}
    values = {"prompt": cond.embeds}
    run = ModuleRun("shot_memory", {}, hooks, None, model=model, learned=learned, captures=caps, values=values)
    server.sample(run)
    hooks.state.steps = 2
    out = model.denoise(cond, shapes, 3, torch.linspace(1.0, 0.0, 3), steppers.STEPPERS["euler"], hooks.stepper(), torch.device("cpu"),
                        wrap=hooks.wrap, state=hooks.state, run_hooks=hooks, noise_edit=values["noise_edit"])
    return out[0], caps["shot_memory"], run


def test_a_run_keeps_its_coarse_noise_and_a_reuse_starts_from_the_liked_layout():
    _, caps, run = generate({"parent": None, "amount": 0.0})
    mine = learning.decode_array(caps["coarse"])
    assert mine.shape == (8, 4, 4) and "fresh" in run.notes[-1] and set(caps) == {"cond", "coarse"}
    parent = np.random.default_rng(1).standard_normal((8, 4, 4)).astype(np.float16)
    _, caps2, run2 = generate({"parent": learning.pack_array(parent), "amount": 0.9})
    child = learning.decode_array(caps2["coarse"]).astype(np.float32)
    cosine = lambda a, b: float((a.ravel() @ b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b)))     # noqa: E731
    assert cosine(child, parent.astype(np.float32)) > 0.8 > cosine(mine.astype(np.float32), parent.astype(np.float32)) and "liked layout" in run2.notes[-1]
    with pytest.raises(ValueError):
        server.sample(ModuleRun("shot_memory", {}, RunHooks(), None))


def test_the_client_goes_fresh_without_a_liked_shot_and_reuses_one_once_liked():
    with pytest.raises(LookupError):
        part.prepare(learning.PrepareRun("shot_memory", {}, None))
    run = learning.PrepareRun("shot_memory", {}, taste.Handle("fox"))
    got, cap = part.prepare(run)
    assert got["parent"] is None and int(cap["parent"]) == -1 and "no liked shot" in run.notes[-1]
    for i in range(6):                                          # six liked shots: reuse beats fresh almost surely over a few draws
        taste.capture("fox", part.KIND, {"id": np.array(100 + i), "parent": np.array(-1), "amount": np.array(0.0, np.float32),
                                         "coarse": np.ones((8, 4, 4), np.float16)}, prompt_id=f"p{i}", keep=part.KEEP)
        taste.rate(f"p{i}", "liked")
    chosen = [part.prepare(learning.PrepareRun("shot_memory", {}, taste.Handle("fox")))[0]["parent"] for _ in range(400)]
    assert any(c is not None for c in chosen)
    got, cap = next((g, c) for g, c in (part.prepare(learning.PrepareRun("shot_memory", {"mode": "manual", "amount": 0.5}, taste.Handle("fox")))
                                        for _ in range(60)) if g["parent"] is not None)
    assert got["amount"] == 0.5 and int(cap["parent"]) >= 100


def test_automatic_layout_rating_reaches_next_h3_run(monkeypatch):
    manifest = {"model": {"files": {"denoiser": {"sha256": "a" * 64}}},
                "inputs": {"prompt": "a fox runs"},
                "plan": [{"module": "shot_memory"}]}
    rng = random.Random(11)
    monkeypatch.setattr(taste.Handle, "rng", lambda self: rng)
    sent, pending, _ = learning.prepare(manifest)
    _, captures, _ = generate(sent["learned"]["shot_memory"])
    learning.finish("layout", pending, {"captures": {"shot_memory": captures}})
    assert taste.rate("layout", "liked")["recorded"] == ["shot_memory"]
    draws = [learning.prepare(manifest)[0]["learned"]["shot_memory"] for _ in range(24)]
    draw = next(d for d in draws if d["parent"])
    np.testing.assert_array_equal(learning.decode_array(draw["parent"]), learning.decode_array(captures["coarse"]))
    _, child, run = generate(draw)
    assert "liked layout" in run.notes[-1] and "coarse" in child
    taste.rate("layout", "disliked", faults={"composition": "framing"})
    assert all(learning.prepare(manifest)[0]["learned"]["shot_memory"]["parent"] is None for _ in range(24))
