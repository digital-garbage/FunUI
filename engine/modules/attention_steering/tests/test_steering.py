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
from engine.modules.attention_steering import ID, START, client, server, text_dials
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.two_stage.server import Stages


def test_toggle_ratings_and_reset(tmp_path, monkeypatch):
    monkeypatch.setattr(taste, "ROOT", tmp_path)
    modules = feature_modules()
    caps = {"backend_version": "6.0.0", "families": {"h3": model_families()["h3"][0].to_public()},
            "modules": sorted(modules), "models": [{"name": n, "kind": k, "sha256": c * 64} for n, k, c in
            (("dit", "denoiser", "b"), ("te", "text_encoder", "c"), ("vv", "vae", "d"))]}
    ui = next(m for m in stations.ui_manifest(caps)["modules"] if m["id"] == ID)
    assert ui["learns"] and ui["category"] == "sampling" and list(ui["settings"]) == [
        "enabled", "force", "force_prompt", "force_previous", "force_sound", "force_structure",
        "interpret", "manual_strength", "interpret_strength", "manual_exploration", "interpret_exploration", "motion_adapter", "motion_taste",
        "favorites", "wide_interpret", "concepts", "reader_adapter", "evolve_chunks"]
    assert "ltx" in ui["settings"]["interpret"]["unavailable_for"] and "h3" not in ui["settings"]["interpret"]["unavailable_for"]
    assert ui["settings"]["force_sound"]["unavailable_for"].count("h3") == 1 and "ltx" not in ui["settings"]["force_sound"]["unavailable_for"]
    key = taste.DEFAULT
    slots = stations.slots_for("h3", caps)
    slots, _ = stations.apply_inputs(slots, {"prompt": {"text": "test"}})
    assert ID not in [s["module"] for s in stations.plan(slots, caps)["prompt"]["plan"]]
    next(s for s in slots if s.get("hidden"))["inputs"]["settings"] = json.dumps({ID: {"enabled": True}})
    manifest = stations.plan(slots, caps)["prompt"]
    assert "taste" not in manifest
    sent, pending, _ = learning.prepare(manifest)
    assert sent["learned"][ID] == dict(zip(("prompt", "temporal"), START), text_dials=list(text_dials.START))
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
    entry, = taste.key_kinds(key)
    assert entry["file"] == "attention_steering.npz"
    assert entry["ratings"] == entry["observations"] == 1
    assert entry["trajectories"] == 1
    assert entry["forecasts"] == 0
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


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_batched_path_magnitudes_match_independent_full_attention(dtype):
    from torch.nn.functional import scaled_dot_product_attention as sdpa
    layout = SimpleNamespace(signature=(4, 3, 2, 2, 0), segments=[(0, 4, "text"), (4, 16, "video")])
    q, k, v = torch.randn(3, 1, 2, 16, 32, generator=torch.Generator().manual_seed(77)).to(dtype)
    snapshot = q.clone()
    strong = (-.16, .12)
    measured = server.compare(q, k, v, layout, *strong, server.adjust)
    assert torch.equal(snapshot, q)
    assert measured.shape == (13, 4) and measured.isfinite().all()
    base = sdpa(q, k, v).float()[:, :, 8:]
    for i, pair in enumerate((strong, *client.TRIALS)):
        target = server.steer(q, k, layout, *pair)
        delta = sdpa(target, k, v).float()[:, :, 8:] - base
        expected = (delta.norm(dim=-1) / base.norm(dim=-1)).mean()
        torch.testing.assert_close(measured[i, 0], expected, atol=1e-5, rtol=.01)


def test_predictions_learn_only_executed_paths_and_ignore_old_records():
    import numpy as np
    x = np.zeros((13, 12))
    x[1, 0], x[2, 0] = 1, -1
    pending = {"paths_v1": x}
    history = [{"rows": {"focus": np.array(START)}, "reward": 1}]
    for i in range(12):
        sign = 1 if i % 2 else -1
        sample = x.copy()
        sample[0, 0] = sign
        history.append({"rows": {"paths_v1": sample}, "reward": sign,
                        "faults": {} if sign > 0 else {"motion": "wrong"}})
    assert not client.predict_unrated(pending, history[:-1])
    result = client.predict_unrated(pending, history)
    forecast = result["forecast_v1"]
    assert forecast[1, 0] > .5 > forecast[2, 0]
    assert (forecast[:, 1:] == 1).all()
    for row in history[1:]:
        row["rows"]["paths_v1"][1:] *= -100
    np.testing.assert_array_equal(client.predict_unrated(pending, history)["forecast_v1"], forecast)


def test_forecast_lives_with_ratings_and_clears_with_them(tmp_path, monkeypatch):
    import numpy as np
    monkeypatch.setattr(taste, "ROOT", tmp_path)
    key = "test"
    pending = {"key": key, "kinds": {ID: (ID, {}, {})}}
    for i in range(13):
        name = f"clip{i}"
        data = {"paths_v1": learning.pack_array(np.full((13, 12), i % 2, np.float32)),
                "focus": learning.pack_array(np.array(START, np.float32))}
        learning.finish(name, pending, {"captures": {ID: data}})
        if not i:
            assert "file" not in taste.key_kinds(key)[0]
        taste.rate(name, "liked" if i % 2 else "disliked")
    entry, = taste.key_kinds(key)
    assert entry["forecasts"] == 1
    assert entry["observations"] == entry["ratings"] == 13
    last = taste.load(key, ID)["rows"][-1]["rows"]
    assert last["forecast_v1"].shape == (13, 4)
    np.testing.assert_allclose(last["baseline_v1"], .5)
    taste.clear_kind(key, ID)
    assert not taste.key_kinds(key)


def test_extended_targets_and_guard():
    for value in (-.24, .24, -.08, .08):
        hooks = RunHooks()
        server.sample(SimpleNamespace(hooks=hooks, learned={"prompt": value, "temporal": -value}))
        assert hooks.has("attention")
    for value in (-.241, .241, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            server.sample(SimpleNamespace(hooks=RunHooks(), learned={"temporal": value}))


def test_related_new_prompt_retrieves_approved_layout_and_focus(tmp_path, monkeypatch):
    from engine.modules.shot_memory import client as shots
    monkeypatch.setattr(taste, "ROOT", tmp_path / "taste")
    monkeypatch.setattr(shots, "choose_parent", lambda rows, *_: (
        next((r for r in rows if r["reward"] > 0), None), "test"))
    manifest = {"model": {"files": {"denoiser": {"sha256": "a" * 64}}},
                "inputs": {"prompt": "woman walking slowly across a large ballroom"},
                "plan": [{"module": ID}, {"module": "shot_memory"}]}
    _, pending, _ = learning.prepare(manifest)
    learning.finish("skipped", pending, {"captures": {}})
    assert not taste.rate("skipped", "liked")["recorded"]
    pack = learning.pack_array
    learning.finish("clip", pending, {"captures": {
        ID: {"focus": pack([-.06, .06])},
        "shot_memory": {"coarse": pack(torch.ones(8, 4, 4).numpy())}}})
    assert set(taste.rate("clip", "liked")["recorded"]) == {ID, "shot_memory"}
    manifest["inputs"]["prompt"] += " tonight"
    sent, _, _ = learning.prepare(manifest)
    assert sent["learned"]["shot_memory"]["parent"]
    assert sent["learned"][ID]["prompt"] < 0
    taste.rate("clip", "disliked", faults={"composition": "placement"})
    assert learning.prepare(manifest)[0]["learned"]["shot_memory"]["parent"] is None
    taste.rate("clip", "disliked", faults={"motion": "wrong"})
    assert learning.prepare(manifest)[0]["learned"]["shot_memory"]["parent"]
    manifest["inputs"]["prompt"] = "ocean waves"
    assert learning.prepare(manifest)[0]["learned"]["shot_memory"]["parent"] is None


def test_a_clip_made_of_ideas_alone_is_learned_under_the_ideas_and_counts_with_the_rest(tmp_path, monkeypatch):
    import numpy as np
    from core.terms import signature
    monkeypatch.setattr(taste, "ROOT", tmp_path)
    modules = feature_modules()
    caps = {"backend_version": "6.0.0", "families": {"h3": model_families()["h3"][0].to_public()},
            "modules": sorted(modules), "models": [{"name": n, "kind": k, "sha256": c * 64} for n, k, c in
            (("dit", "denoiser", "b"), ("te", "text_encoder", "c"), ("vv", "vae", "d"))]}

    def made(only):
        slots = stations.slots_for("h3", caps)
        slots, _ = stations.apply_inputs(slots, {"prompt": {"text": "a red kite over the sea"}})
        wanted = {ID: {"enabled": True}, **({"ideas": {"enabled": True, "use": "only"}} if only else {})}
        next(s for s in slots if s.get("hidden"))["inputs"]["settings"] = json.dumps(wanted)
        return stations.plan(slots, caps)["prompt"]

    def run(only, dropped, clip):
        sent, pending, _ = learning.prepare(made(only))
        sent["plan"] = [s for s in sent["plan"] if s["module"] == ID]
        job, hooks = Stations(sent, modules), RunHooks()
        net = tiny_h3(blocks=12)
        cond = H3Conditioning(torch.randn(1, 4, 48), torch.ones(4, dtype=torch.long))
        ideas = H3Conditioning(torch.full((1, 4, 48), 2.), torch.ones(4, dtype=torch.long))
        values = {"prompt": cond.embeds, "spoken": "a red kite over the sea"}
        if dropped:
            values.update(prompt_dropped=True, own_prompt=False, chunk_prompt=ideas.embeds, ideas_told="The subject waves.")
        job.join("sample", None, hooks, model=net, values=values)
        hooks.state.steps = 5
        stages = Stages({"steps": 3, "refine_steps": 2, "size": .5}, lambda _: None)
        net.denoise(ideas if dropped else cond, [torch.Size([1, 8, 3, 8, 12]), torch.Size([1, 6, 2, 5])], 3, schedules.h3_refine(net.sampling, 5),
                    steppers.h3_detail, hooks.stepper(), torch.device("cpu"), wrap=hooks.wrap, state=hooks.state, run_hooks=hooks, stages=stages, note=lambda _: None)
        learning.finish(clip, pending, {"captures": job.captures})
        assert taste.rate(clip, "liked")["recorded"] == [ID]
        return sent

    run(only=True, dropped=True, clip="ideas")
    row, = taste.Handle(taste.DEFAULT).rows(ID)
    assert np.array_equal(row["rows"]["terms_v1"], signature("The subject waves.")) and np.allclose(row["rows"]["cond"], 2.)
    assert not {"words_v2", "contexts_v2", "told_cond_v1"} & set(row["rows"])
    assert learning.known_cond("a red kite over the sea") is None          # the ideas are not remembered as the typed prompt

    def counted(only):
        return next(n for n in learning.prepare(made(only))[2] if "model ratings" in n)
    assert "1 model ratings, 0 matching" in counted(False) and "1 model ratings, 0 matching" in counted(True)
    run(only=False, dropped=False, clip="typed")
    assert "2 model ratings, 1 matching" in counted(False) and "2 model ratings, 0 matching" in counted(True)
