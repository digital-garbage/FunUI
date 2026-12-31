"""Synthetic motion fields and a small H3 with the production sampling path."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from client import learning, taste
from engine.modules.attention_steering import adapter, motion_adapter as ma
from .test_interpretation import bench, same, send
from .test_motion_taste import track

ON = {"enabled": True, "motion_adapter": True}


def test_motion_components_and_prefix():
    v = torch.randn((1, 24, 9, 12, 12), generator=torch.Generator().manual_seed(3))
    for t in range(3, 9):
        v[:, :, t, 3:9, 3:9] = v[:, :, t-1, 3:9, 2:8]
    original = v.clone()
    outputs = []
    for axis in np.eye(ma.WIDTH):
        out = ma.adjust(v, 2, axis.tolist(), 0.)
        assert torch.equal(v[:, :, :3], out[:, :, :3])
        assert not torch.equal(v, out)
        assert all(not torch.equal(x, out) for x in outputs)
        torch.testing.assert_close(torch.linalg.vector_norm(v, dim=(1, 3, 4)), torch.linalg.vector_norm(out, dim=(1, 3, 4)))
        outputs.append(out)
    assert torch.equal(v, original)
    assert ma.adjust(v, 8, axis.tolist(), 0.) is v


def test_motion_learning_and_reset(bench):
    plain = send(bench, {"enabled": True})[0]
    model = bench.model()
    calls = []
    with model.denoiser.blocks[0].register_forward_pre_hook(lambda m, args: calls.append(args[0].clone())):
        send(bench, {"enabled": True})
        made, data, pending, _ = send(bench, ON)
    assert len(calls) == 8
    for first, other in zip(calls[:4], calls[4:]):
        assert not torch.equal(first, other)
        assert torch.equal(first[0], other[0])
    assert any("motion adapter 4/4 steps changed" in n for n in made.notes)
    assert not same(plain, made) and same(made, send(bench, ON)[0])
    assert same(plain, send(bench, {"enabled": True})[0])
    assert ma.ROW in data and ma.TRACK in data
    learning.finish("one", pending, {"captures": made.captures})
    taste.rate("one", "liked", grade="exceptional")
    assert taste.Handle("fox").rows(ma.KIND)[0]["grade"] == "exceptional"
    following, next_data, _, _ = send(bench, ON)
    assert any("rated trials 1" in n and "motion adapter" in n for n in following.notes)
    assert not np.array_equal(next_data[ma.ROW], data[ma.ROW])
    taste.clear_kind("fox", ma.KIND)
    assert taste.counts("fox", "attention_steering") == (1, 0)
    np.testing.assert_array_equal(send(bench, ON)[1][ma.ROW], data[ma.ROW])


@pytest.mark.parametrize("reading", [False, True])
def test_motion_stream(bench, reading):
    settings = dict(ON, interpret=reading, concepts=True, favorites=True, reader_adapter=True, motion_taste=True,
                    wide_interpret=True, evolve_chunks=True)
    def run(on):
        request = bench.request({"attention_steering": dict(settings, motion_adapter=on),
                                 "streaming": {"enabled": True}})
        manifest, pending, _ = learning.prepare({**request, "taste": {"key": "fox"}})
        return bench.clip(manifest), pending
    plain, _ = run(False)
    made, pending = run(True)
    assert any("motion adapter changed 8 steps across 2 chunks" in n for n in made.notes)
    assert len(made.latents) == 4 and all(not torch.equal(plain.latents[i], made.latents[i]) for i in (0, 2))
    learning.finish("one", pending, {"captures": made.captures})
    taste.rate("one", "liked")
    assert taste.counts("fox", ma.KIND) == (1, 0)
    assert taste.Handle("fox").rows(ma.KIND)[0]["rows"][ma.TRACK].shape == (3, 6, 4, 110)


def test_motion_feedback():
    scope = np.frombuffer(bytes.fromhex(adapter.scope({}, "motion")), dtype=np.uint8)
    trial = np.full((2, ma.WIDTH), .2)
    rows = []
    run = SimpleNamespace(model_files={}, settings=ON, taste=SimpleNamespace(rows=lambda kind: rows), seed=123)
    def plan(**faults):
        rows[:] = [{"reward": -1, "faults": faults, "rows": {ma.SCOPE: scope, ma.ROW: trial}}] if faults else []
        return np.array(ma.prepare(run, [])["trial"])[0]
    base = plan()
    np.testing.assert_array_equal(base, plan(quality="blurry"))
    assert plan(motion="little")[4] > base[4] > plan(motion="excessive")[4]
    assert np.linalg.norm(plan(variability="repetitive")) > np.linalg.norm(base) > np.linalg.norm(plan(variability="inconsistent"))
    assert not np.array_equal(base, plan(motion="wrong"))
    plan()
    legacy = [{"reward": 1, "rows": {ma.TRACK: track([.6, 0.])}}]
    prior = ma.prepare(run, legacy)
    assert prior["examples"] == 1 and prior["count"] == 0 and prior["trial"][0][0] > base[0]
    for i in range(8):
        value = (-1)**i * .4
        x = np.zeros((2, ma.WIDTH))
        x[0, 0] = value
        rows.append({"reward": 1, "rows": {ma.SCOPE: scope, ma.ROW: x, ma.TRACK: track([value, 0.])}})
    assert ma.prepare(run, [])["measured"] == 8


def test_foreground_tracks_subject_over_pan():
    v = torch.randn((1, 24, 2, 20, 20), generator=torch.Generator().manual_seed(23))
    v[:, :, 1] = v[:, :, 0].roll(1, -1)
    subject = [0.] * 7 + [1.]
    evidence = []
    pan = ma.adjust(v, 0, subject, 0., evidence)
    assert not evidence[0]
    torch.testing.assert_close(pan, v, atol=2e-6, rtol=1e-5)
    v[:, :, 1, 6:14, 6:14] = v[:, :, 0, 5:13, 6:14]
    moving = ma.adjust(v, 0, subject, 0., evidence)
    assert evidence[-1]
    change = (moving - v).abs().mean((0, 1, 2))
    assert change[7:13, 7:13].mean() > 5 * change[:4].mean()


def test_explicit_prompt_and_correction_reduce_both_adapters(bench):
    brief = "a fox runs"
    long = ("a red fox runs across a snowy field at sunrise, pauses near a pine tree, "
            "turns to look at the river and walks slowly toward the bridge")
    assert adapter.freedom(brief) == 1.
    assert adapter.freedom(long, 1) < adapter.freedom(long) < .5
    settings = dict(ON, interpret=True, reader_adapter=True)
    def generate(text):
        request = bench.request({"attention_steering": settings}, prompt=text)
        manifest, pending, _ = learning.prepare({**request, "taste": {"key": "fox"}})
        return bench.clip(manifest), pending
    first, pending = generate(brief)
    assert any("reader strength 100%" in s and "motion strength 100%" in s for s in first.notes)
    learning.finish("short", pending, {"captures": first.captures})
    taste.rate("short", "disliked", faults={"adherence": "missing"}, marks={"words": "fox"})
    second, _ = generate(brief)
    assert any("reader strength 65%" in s and "motion strength 65%" in s for s in second.notes)
    detailed, _ = generate(long)
    assert any("reader strength" in s and "reader strength 100%" not in s for s in detailed.notes)


def test_block_changes_beyond_input_only(bench, monkeypatch):
    from engine.tests import tiny_h3
    monkeypatch.setitem(tiny_h3.DENOISER, "num_layers", 50)
    visits = []
    apply = ma.Motion.block

    def check(self, i, hidden, layout, offset=0):
        before = hidden.clone()
        apply(self, i, hidden, layout, offset)
        changed = (before != hidden).any(-1)
        if i < 16:
            a, b = next((a, b) for a, b, kind in layout.segments if kind == "video")
            assert not changed[:a+self.skip].any() and not changed[b:].any()
            assert changed.any()
            visits.append((self.run.hooks.state.step, i))
        else:
            assert not changed.any()

    monkeypatch.setattr(ma.Motion, "block", check)
    full, data, pending, _ = send(bench, ON)
    assert set(visits) == {(step, i) for step in range(4) for i in range(16)}
    assert any("motion blocks 0-15: 16/16 changed (64/64 block steps)" in n for n in full.notes)
    assert data[ma.DEPTH].shape == (3, 16) and data[ma.DEPTH][2].all()
    monkeypatch.setattr(ma.Motion, "block", lambda *args: None)
    old, previous, _, _ = send(bench, ON)
    np.testing.assert_array_equal(data[ma.ROW], previous[ma.ROW])
    assert ma.DEPTH not in previous and not same(full, old)
    learning.finish("depth", pending, {"captures": full.captures})
    taste.rate("depth", "liked", grade="exceptional")
    row = taste.Handle("fox").rows(ma.KIND)[0]
    trial = row["rows"][ma.DEPTH]
    learned = np.array(ma.depths([row], 3, 0.))[0]
    assert np.all((learned - .20) * trial[1] > 0)
    masked = trial.copy()
    masked[2, :8] = 0
    partial = dict(row, rows={ma.DEPTH: masked})
    np.testing.assert_allclose(ma.depths([partial], 3, 0.)[0][:8], .20)
    assert ma.depths([{"rows": {}}], 3, .6) == ma.depths([], 3, .6)


def test_reader_repetition_leaves_exploration_independent():
    identity = adapter.scope({}, "once")
    target = np.frombuffer(bytes.fromhex(identity), dtype=np.uint8)
    rows = [{"prompt_id": str(i), "rows": {adapter.SCOPE: target, adapter.ROW: np.full((8, 8), .2)},
             "reward": 1} for i in range(4)]
    history = [{"prompt_id": str(i), "rows": {"motion_v1": track([.4, 0.])}} for i in range(4)]
    run = SimpleNamespace(model_files={}, reading="once", taste=SimpleNamespace(rows=lambda kind: rows), seed=3)
    repeated = adapter.prepare(run, .6, history)
    assert 0 < repeated["recall"] < 1
    history[-1]["rows"]["motion_v1"] = track([-.4, 0.])
    new = adapter.prepare(run, .6, history)
    assert new["recall"] == 1. and new["trial"] == repeated["trial"]
    assert new["weights"] == repeated["weights"]
    rows[-1]["faults"] = {"variability": "repetitive"}
    assert adapter.prepare(run, .6, history)["recall"] == .3


def test_reader_bound_and_weak_recall():
    run = SimpleNamespace(values={"sampling_manifest": {"model": {"files": {}}}}, model=SimpleNamespace())
    plan = dict(scope=adapter.scope({}, "once"), count=2, weights=np.full((8, 8), .24).tolist(),
                trial=(.3 * np.eye(8)).tolist())
    words = torch.randn(20, 128, generator=torch.Generator().manual_seed(46))
    fixed = adapter.Reader(run, dict(plan, recall=0.)).apply(words, False)
    regular = adapter.Reader(run, plan).apply(words, False)
    assert not torch.equal(words, fixed) and not torch.equal(fixed, regular)
    assert ((regular - words).norm(dim=1) / words.norm(dim=1)).max() <= .05001


def test_motion_block_shards_match_single_device():
    from engine.models.h3 import cards
    from engine.models.h3.tests.test_parallel import tiny_model
    model = tiny_model()
    state = SimpleNamespace(step=0, steps=1, reading=False, probing=False)
    run = SimpleNamespace(values={"sampling_manifest": {"model": {"files": {}}}},
                          model=SimpleNamespace(denoiser=model), hooks=SimpleNamespace(state=state))
    plan = dict(scope=adapter.scope({}, "motion"), trial=[[.3]*8, [.2]*8], depth=ma.depths([], 2, .6))
    motion = ma.Motion(run, plan)
    generator = torch.Generator().manual_seed(5)
    video = motion(torch.randn(1, 8, 3, 4, 4, generator=generator), 0)
    audio = torch.randn(1, 6, 2, 5, generator=generator)
    text = torch.randn(1, 4, 24, generator=generator)

    def sample():
        return model(video, audio, .7, text, {"motion_block": motion.block})

    full = sample()
    model.cards = cards.Cards(["cpu"] * 3)
    split = sample()
    assert model.cards.steps == 1
    for first, second in zip(full, split):
        torch.testing.assert_close(first, second, atol=1e-4, rtol=1e-4)
