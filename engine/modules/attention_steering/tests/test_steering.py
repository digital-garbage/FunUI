import json
from types import SimpleNamespace

import pytest
import torch

from backend.hooks import RunHooks
from backend.modules import Stations, feature_modules
from backend.runner import model_families
from backend.sampling import schedules, steppers
from client import learning, stations, taste
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.attention_steering import ID, START, client, server
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.two_stage.server import Stages


def test_toggle_ratings_and_reset(tmp_path, monkeypatch):
    monkeypatch.setattr(taste, "ROOT", tmp_path)
    modules = feature_modules()
    caps = {"backend_version": "6.0.0", "families": {"h3": model_families()["h3"][0].to_public()},
            "modules": sorted(modules), "models": [{"name": n, "kind": k, "sha256": c * 64} for n, k, c in
            (("dit", "denoiser", "b"), ("te", "text_encoder", "c"), ("vv", "vae", "d"))]}
    ui = next(m for m in stations.ui_manifest(caps)["modules"] if m["id"] == ID)
    assert ui["learns"] and ui["category"] == "sampling" and list(ui["settings"]) == ["enabled"]
    key = ui["ratingKeys"]["dit"]
    slots = stations.slots_for("h3", caps)
    slots, _ = stations.apply_inputs(slots, {"prompt": {"text": "test"}})
    assert ID not in [s["module"] for s in stations.plan(slots, caps)["prompt"]["plan"]]
    next(s for s in slots if s.get("hidden"))["inputs"]["settings"] = json.dumps({ID: {"enabled": True}})
    manifest = stations.plan(slots, caps)["prompt"]
    assert "taste" not in manifest and client.automatic_key(manifest) == key
    sent, pending, _ = learning.prepare(manifest)
    assert sent["learned"][ID] == dict(zip(("prompt", "temporal"), START))
    job, hooks = Stations(sent, modules), RunHooks()
    net = tiny_h3(blocks=12)
    job.join("sample", None, hooks, model=net, values={})
    hooks.state.steps = 5
    cond = H3Conditioning(torch.randn(1, 4, 48), torch.ones(4, dtype=torch.long))
    shapes = [torch.Size([1, 8, 3, 8, 12]), torch.Size([1, 6, 2, 5])]
    grid = schedules.h3_refine(net.sampling, 5)
    def generate(h):
        stages = Stages({"steps": 3, "refine_steps": 2, "size": .5}, lambda _: None)
        return net.denoise(cond, shapes, 3, grid, steppers.h3_detail, h.stepper(), torch.device("cpu"),
                           wrap=h.wrap, state=h.state, run_hooks=h, stages=stages, note=lambda _: None)
    v0, a0 = generate(RunHooks())
    v1, a1 = generate(hooks)
    assert not torch.equal(v1, v0)
    assert a0.shape == a1.shape and torch.isfinite(a1).all()
    assert any("Steering applied," in note for note in job.notes)
    learning.finish("clip", pending, {"captures": job.captures})
    assert taste.rate("clip", "disliked")["recorded"] == [ID]
    assert learning.prepare(manifest)[0]["learned"] != sent["learned"]
    assert taste.rate("clip", "liked")["updated"] == [ID]
    liked = learning.prepare(manifest)[0]["learned"][ID]
    assert (liked["prompt"], liked["temporal"]) == pytest.approx(tuple(x * .85 for x in START))
    learning.finish("pending", pending, {"captures": job.captures})
    taste.capture("other", ID, {"focus": START}, prompt_id="pending")
    taste.clear_kind(key, ID)
    assert taste.rate("pending", "liked")["recorded"] == [ID]
    assert taste.counts("other", ID) == (1, 0) and taste.counts(key, ID) == (0, 0)
    assert learning.prepare(manifest)[0]["learned"] == sent["learned"]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_only_later_video_queries_change(dtype):
    layout = SimpleNamespace(signature=(2, 3, 4, 4, 2), segments=[(0, 2, "text"), (2, 6, "audio"), (6, 18, "video")])
    q, k = torch.randn(2, 1, 3, 18, 32, generator=torch.Generator().manual_seed(5)).to(dtype)
    out = server.steer(q, k, layout, .06, -.06)
    assert torch.equal(out[:, :, :10], q[:, :, :10])
    assert not torch.equal(out, q)
    assert torch.equal(server.steer(q, torch.zeros_like(k), layout, .06, .06), q)
    assert server.steer(q, k, layout, 0, 0) is q


def test_ratings_can_select_a_stronger_pair_and_are_repeatable():
    import numpy as np
    rows = []
    preferred = (-.06, .06)
    previous = None
    for i in range(104):
        if i == 64:
            preferred = (.06, -.06)
        focus = client.choose(rows)
        assert focus == client.choose(rows)
        assert focus != previous
        previous = focus
        good = client.NEAR.get(focus, focus) == preferred
        rows.append({"rows": {"focus": np.array(focus, np.float32)}, "reward": 1 if good else -1})
    assert sum(r["reward"] > 0 for r in rows[:64]) > 32
    assert sum(r["reward"] > 0 for r in rows[-16:]) >= 10
    assert client.choose([]) == START


def test_detailed_rating_preserves_other_axes_and_replaces_previous(tmp_path, monkeypatch):
    monkeypatch.setattr(taste, "ROOT", tmp_path)
    taste.capture("test", ID, {"focus": START}, prompt_id="clip")

    def read():
        row, = taste.load("test", ID)["rows"]
        return client.feedback(row), client.choose([row])

    taste.rate("clip", "disliked", faults={"quality": "blurry", "composition": "framing"})
    assert read()[0] == (1, 0, 0, 1)
    taste.rate("clip", "disliked", faults={"motion": "little"})
    votes, motion = read()
    assert votes == (0, 1, 1, 1)
    taste.rate("clip", "disliked", faults={"motion": "wrong"})
    assert read()[1] != motion
    taste.rate("clip", "disliked", faults={"variability": "repetitive"})
    assert read()[0] == (1, 1, 1, 0)
    taste.rate("clip", "liked")
    assert read()[0] == (1, 1, 1, 1)
    taste.rate("clip", "disliked")
    assert read()[0] == (0, 0, 0, 0)
    with pytest.raises(ValueError):
        taste.rate("clip", "disliked", faults={"quality": "missing"})
    taste.rate("clip", None)
    assert taste.load("test", ID)["rows"] == []


def test_normal_log_reports_missing_hook_once(monkeypatch):
    from client import runs
    from core import log, log_policy
    notes, logged = [], []
    hooks = RunHooks()
    hooks.state.steps = 2
    server.sample(SimpleNamespace(hooks=hooks, learned={}, note=notes.append))
    report, = hooks.points["step_after"]
    for i in (0, 1, 1):
        report(i, None, None)
    monkeypatch.setattr(log_policy, "xverbose", False)
    monkeypatch.setattr(log, "info", lambda source, text: logged.append(text))
    runs._log_notes(["Attention steering: " + n for n in notes] + ["Other: detail"])
    assert logged == notes and len(notes) == 1
    assert "no indexed sampling attention calls" in notes[0]


def test_block_boundaries_and_zero_prompt():
    layout = SimpleNamespace(signature=None, segments=[(0, 2, "text"), (2, 10, "video")])
    q, k = torch.randn(2, 1, 2, 10, 32, generator=torch.Generator().manual_seed(7)).half()
    assert server.steer(q, k, layout, 0, .06) is q
    layout.signature = (2, 2, 2, 2, 0)
    hooks = RunHooks()
    hooks.state.steps = 2
    server.sample(SimpleNamespace(hooks=hooks, learned={"prompt": 0, "temporal": .06}))
    attend = hooks.wrap("attention", lambda q, k, v, info: q)
    for block in (9, 10, 45, 46):
        out = attend(q, k, k, {"block_index": block, "layout": layout})
        assert torch.equal(q, out) == (block in (9, 46))
        delta = out[:, :, 6:].float() - q[:, :, 6:].float()
        logits = delta @ k.float().transpose(-2, -1) / 32**.5
        assert (logits[..., :2].mean(-1) - logits[..., 2:].mean(-1)).abs().max() <= .00101
