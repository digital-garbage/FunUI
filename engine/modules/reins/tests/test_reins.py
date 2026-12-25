import json

import numpy as np
import pytest
import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun, Stations, feature_modules
from backend.runner import model_families
from backend.sampling import steppers
from client import learning, stations, taste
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


def test_enabled_steering_reports_when_it_is_only_learning():
    hooks = RunHooks()
    model = tiny_h3(blocks=6)
    for strength, expected in [(0.0, "strength is zero"), (0.5, "no steering direction")]:
        run = ModuleRun("reins", {"strength": strength}, hooks, None, model=model, learned={"dirs": {}, "steer": [2]})
        server.sample(run)
        assert expected in run.notes[0]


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


@pytest.mark.parametrize("pinned_steppe", [False, True])
def test_h3_plan_learns_from_rated_runs_and_changes_a_repeat_seed(pinned_steppe, monkeypatch):
    from engine.modules.two_stage.server import Stages

    monkeypatch.setattr(stations, "HIDDEN_MODIFIERS", stations.HIDDEN_MODIFIERS - {"reins"})
    installed = feature_modules()
    caps = {"backend_version": "6.0.0", "families": {"h3": model_families()["h3"][0].to_public()},
            "modules": sorted(installed), "models": [{"name": n, "kind": k, "sha256": c * 64} for n, k, c in
                                                    (("dit", "denoiser", "b"), ("te", "text_encoder", "c"), ("vv", "vae", "d"))]}
    slots = stations.slots_for("h3", caps)
    next(s for s in slots if s.get("hidden"))["inputs"]["settings"] = json.dumps({
        "reins": {"enabled": True, "blocks": "2-3", "strength": 0.01}, "taste": {"key": "fox"}})
    slots, _ = stations.apply_inputs(slots, {"prompt": {"text": "a fox"}, "sampling": {"steps": 3}})
    plan = stations.plan(slots, caps)
    assert plan["queueable"], plan["incomplete"]
    manifest = dict(plan["prompt"], taste={"key": "fox"})
    assert {"station": "sample", "module": "reins"} in manifest["plan"]

    model = tiny_h3()
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.ones(4, dtype=torch.long))
    shapes = [torch.Size([1, 8, 3, 8, 8]), torch.Size([1, 6, 2, 5])]

    def sample(seed, rating=None):
        sent, pending, _ = learning.prepare(dict(manifest, seed=seed))
        job, hooks = Stations(sent, installed), RunHooks()
        job.join("sample", None, hooks, model=model, values={})
        hooks.state.steps = 3
        extra = {}
        if pinned_steppe:  # only the small grid is denoised, with its own resized pin and row layout
            extra = {"stages": Stages({}, job.notes.append, steppe=True),
                     "keyframes": [{"index": 0, "latent": torch.zeros(1, 8, 1, 8, 8)}]}
        video, _ = model.denoise(cond, shapes, seed, torch.linspace(1, 0, 4), steppers.euler, hooks.stepper(), torch.device("cpu"),
                                 wrap=hooks.wrap, state=hooks.state, run_hooks=hooks, **extra)
        assert set(job.captures["reins"]) == {str(i) for i in range(6)}
        if rating:
            learning.finish(str(seed), pending, {"captures": job.captures})
            assert "reins" in taste.rate(str(seed), rating)["recorded"]
        return video

    baseline = sample(1, "liked")
    sample(2, "disliked")
    sample(3, "liked")
    assert torch.equal(sample(1), baseline)
    sample(4, "disliked")
    assert not torch.allclose(sample(1), baseline)
    manifest["settings"]["reins"]["strength"] = 0.0
    assert torch.equal(sample(1), baseline)
