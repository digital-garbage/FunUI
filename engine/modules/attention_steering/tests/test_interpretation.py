"""Synthetic ratings through the real request path and a tiny H3."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from client import learning, taste
from core import log_policy
from engine.models.h3 import server as h3
from engine.modules.attention_steering import interpretation as policy
from engine.tests import tiny_h3

ON = {"enabled": True, "interpret": True}


@pytest.fixture
def bench(tmp_path, monkeypatch):
    monkeypatch.setattr(h3, "H3", tiny_h3.TinyH3)
    monkeypatch.setattr(h3, "mp4_bytes", lambda *a, **k: b"")
    monkeypatch.setattr(taste, "ROOT", tmp_path / "taste")
    return tiny_h3.Bench(tmp_path)


def send(bench, settings, reading="once", seed=3):
    request = bench.request({"attention_steering": settings, "text_reading": {"enabled": True, "reading": reading}}, seed=seed)
    manifest, pending, notes = learning.prepare({**request, "taste": {"key": "fox"}})
    made = bench.clip(manifest)
    kept = {n: learning.decode_array(e) for n, e in made.captures.get("attention_steering", {}).items()}
    return made, kept, pending, notes


def same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.latents, b.latents))


@pytest.mark.parametrize("reading", policy.READINGS)
def test_request_to_rating(bench, reading):
    plain = send(bench, {"enabled": True}, reading)[0]
    made, data, pending, notes = send(bench, ON, reading)
    assert not same(plain, made)
    assert data[policy.ROW].shape == (9,)
    assert data[policy.ROW][0] == policy.READINGS.index(reading)
    assert np.linalg.norm(data[policy.ROW][6:]) > 0
    reports = [n.partition(": ")[2] for n in made.notes if "Learned interpretation" in n]
    assert len(reports) == 1 and log_policy.steering_report(reports[0]) and log_policy.generation_report(reports[0])
    assert "Learned interpretation from 0 ratings, strength " in reports[0]
    assert "exploration " in reports[0] and "9 observations" in reports[0]
    assert "direction confidence 0.00, random weight " in reports[0]
    assert not any("Learned interpretation" in n for n in plain.notes)
    assert same(plain, send(bench, {"enabled": True}, reading)[0])
    assert same(made, send(bench, ON, reading)[0])
    learning.finish("one", pending, {"captures": made.captures})
    taste.rate("one", "liked")
    following, next_data, _, notes = send(bench, ON, reading)
    assert any("Learned interpretation from 1 rating," in n for n in following.notes)
    assert any("interpretation from 1 ratings" in n for n in notes)
    assert not np.allclose(data[policy.ROW][1:6], next_data[policy.ROW][1:6])


def test_manual_and_forced(bench):
    settings = dict(ON, manual_strength=True, interpret_strength=2., manual_exploration=True, interpret_exploration=0.)
    row = send(bench, settings)[1][policy.ROW]
    assert row[1:3].tolist() == [2., 0.]
    np.testing.assert_allclose(row[:6], send(bench, settings, seed=44)[1][policy.ROW][:6])
    zero, kept, _, _ = send(bench, dict(settings, interpret_strength=0.))
    assert same(zero, send(bench, {"enabled": True})[0]) and policy.ROW not in kept
    assert policy.ROW not in send(bench, dict(ON, force=True, force_prompt=.1))[1]


def test_exploration_feedback():
    run = SimpleNamespace(settings={}, seed=3)
    def ask(faults):
        row = {"rows": {policy.ROW: np.array([0, .35, .6, 1., 0., 0., 0., 1., 0.])}, "faults": faults, "reward": -1}
        return policy.choose(run, [], [row]*5)[0]
    original = policy.choose(run, [], [])[0]
    assert ask({"variability": "repetitive"})[1] > original[1] > ask({"variability": "inconsistent"})[1]
    assert ask({"adherence": "missing"})[0] < original[0]
    run.settings = {"manual_exploration": True, "interpret_exploration": .2}
    assert ask({"variability": "repetitive"})[1] == .2
    run.settings = {"manual_strength": True, "interpret_strength": .8}
    assert ask({"variability": "repetitive"})[0] == .8
    assert ask({"variability": "repetitive"})[1] > original[1]


def test_likes_dislikes_and_observations_change_the_plan():
    run = SimpleNamespace(settings={}, seed=7)
    def rated(reward, response):
        return {"reward": reward, "rows": {policy.ROW: np.array([0., .65, .85, 1., 0., 0., 0., response, 0.])}}
    liked, disliked = rated(1, .2), rated(-1, -.2)
    good, bad = [policy.choose(run, [], [row])[0] for row in (liked, disliked)]
    assert good[0] > bad[0] and good[1] > bad[1]
    first = policy.choose(run, [], [liked, disliked])[0]
    reverse = policy.choose(run, [], [rated(1, -.2), rated(-1, .2)])[0]
    assert first[:2] == reverse[:2] and first[2:] != reverse[2:]
    run.reading = "twice"
    assert policy.choose(run, [], [liked, disliked])[1] == 0


def test_bad_and_old_history_is_ignored():
    run = SimpleNamespace(settings={}, seed=1)
    broken = [{"rows": {policy.ROW: x}} for x in (None, np.zeros(1), np.full(9, np.nan), np.zeros(9))]
    assert policy.choose(run, [], broken) == policy.choose(run, [], [])


def test_first_block_every_step_preserves_anchor_and_picture(bench):
    bench.clip(bench.request({}))
    model = bench.model()
    media = {"reference_1": bench.add_picture(130)}
    calls, reads = [], []

    def record(module, args):
        calls.append(args[3].clone())

    def read(module, args):
        reads.append(1)

    with model.denoiser.register_forward_pre_hook(record), model.text_encoder.model.register_forward_pre_hook(read):
        for settings in ({"enabled": True}, ON):
            manifest, _, _ = learning.prepare(bench.request({"attention_steering": settings}, media=media))
            bench.clip(manifest)
    assert len(reads) == 2 and len(calls) == 8
    n = len(model.tokenizer.encode_text(manifest["inputs"]["prompt"]))
    assert calls[0].shape[1] > n
    for before, after in zip(calls[:4], calls[4:]):
        assert torch.equal(before[:, :-n], after[:, :-n])
        assert not torch.equal(before[:, -n:], after[:, -n:])
        torch.testing.assert_close(before.float().norm(dim=-1), after.float().norm(dim=-1), rtol=.005, atol=.001)


def test_unrated_directions_have_no_preferred_sign():
    draws = np.array([policy.choose(SimpleNamespace(settings={}, seed=i), [], [])[0][2:] for i in range(1000)])
    assert np.abs(draws.mean(axis=0)).max() < .06
    assert np.abs((draws > 0).mean(axis=0) - .5).max() < .05


def test_memory_weights_and_older_votes():
    long, short = policy.memories(np.ones(151))
    assert long[0] == pytest.approx(.5) and short[-16] == pytest.approx(.5)
    run = SimpleNamespace(settings={"manual_exploration": True, "interpret_exploration": 0}, seed=0)
    vote = {"reward": 1, "rows": {policy.ROW: np.array([0., .6, .8, 0., 0., -1., 0., 0., 0.])}}
    recent = [dict(vote, faults={"variability": "repetitive"})] * 100
    plan, n = policy.choose(run, [], [vote] * 100 + recent)
    assert n == 200 and plan[4] == pytest.approx(-1.)


def test_agreement_narrows_search_at_the_same_exploration():
    run = SimpleNamespace(settings={"manual_exploration": True, "interpret_exploration": .6}, seed=4)
    def stats(rewards):
        rows = [{"reward": reward, "rows": {policy.ROW: np.array([0., .35, .6, (-1.)**i, 0., 0., 0., 0., 0.])}}
                for i, reward in enumerate(rewards)]
        report = {}
        policy.choose(run, [], rows, stats=report)
        return report
    clear = stats([1, -1] * 40)
    ambiguous = stats([1, 1, -1, -1] * 20)
    assert clear["confidence"] > .8 and ambiguous["confidence"] < .1
    assert 0 < clear["radius"] < .4 < 1 < ambiguous["radius"]


def test_synthetic_preference_can_reverse_after_two_hundred_votes():
    rows, scores = [], []
    target = policy.unit(np.array([-.7, .4, -.4]))
    for i in range(400):
        run = SimpleNamespace(settings={}, seed=i+17)
        plan, _ = policy.choose(run, [], rows)
        score = (target if i < 200 else -target) @ plan[2:]
        scores.append(score)
        rows.append({"reward": 1 if score > 0 else -1, "rows": {policy.ROW: np.array([0., *plan, 0., 0., 0.])}})
    assert np.mean(scores[100:200]) > .55 and np.mean(scores[300:]) > .55


def test_distinct_favorites():
    def vote(sign, reward=1):
        return {"rows": {policy.ROW: np.array([0., .35, .6, sign, 0., 0., 0., 0., 0.])}, "reward": reward}
    history = [vote(1), vote(-1)] * 12
    run = SimpleNamespace(settings=dict(ON, favorites=True), seed=0)
    draws = []
    for seed in range(32):
        run.seed = seed
        stats = {}
        trial = policy.choose(run, [], history, stats=stats)[0]
        assert stats["favorites"] == 2
        assert trial == policy.choose(run, [], history)[0]
        draws.append(trial[2])
    assert min(draws) < -.9 and max(draws) > .9
    policy.choose(run, [], history + [vote(-1, -1)] * 15, stats=stats)
    assert stats["favorites"] == 1


def test_wider_reading(bench, monkeypatch):
    from dataclasses import replace
    monkeypatch.setattr(tiny_h3, "TEXT", replace(tiny_h3.TEXT, num_hidden_layers=12))
    plain, old, _, _ = send(bench, ON)
    settings = dict(ON, wide_interpret=True)
    made, data, pending, _ = send(bench, settings)
    assert not same(plain, made)
    np.testing.assert_array_equal(data[policy.ROW][:6], old[policy.ROW][:6])
    assert data[policy.WIDE].shape == (9,) and np.linalg.norm(data[policy.WIDE][6:]) > 0
    assert same(plain, send(bench, ON)[0])
    learning.finish("wide", pending, {"captures": made.captures})
    taste.rate("wide", "liked")
    following = send(bench, settings)[0]
    assert any("extra layers from 1 rating" in n for n in following.notes)


@pytest.mark.parametrize("options", [{}, {"motion_continuity": False, "cache": "on"},
                                     {"mode": "mix"}, {"continue_wording": True}, {"timed": "1: a bird flies"}])
def test_evolving_stream(bench, options):
    def stream(vary):
        settings = dict(ON, evolve_chunks=vary, motion_taste=True)
        request = bench.request({"attention_steering": settings, "streaming": {"enabled": True, **options}})
        manifest, pending, _ = learning.prepare({**request, "taste": {"key": "fox"}})
        made = bench.clip(manifest)
        kept = {n: learning.decode_array(e) for n, e in made.captures["attention_steering"].items()}
        return made, kept, pending

    plain, base, _ = stream(False)
    made, data, pending = stream(True)
    assert any("2 chunks, 18 observations" in n for n in made.notes), [n for n in made.notes if "Steering" in n]
    assert torch.equal(plain.latents[0], made.latents[0])
    assert not torch.equal(plain.latents[-2], made.latents[-2])
    assert not np.allclose(base[policy.ROW][3:6], data[policy.ROW][3:6])
    assert not np.array_equal(base["motion_v1"], data["motion_v1"])
    learning.finish("stream", pending, {"captures": made.captures})
    taste.rate("stream", "liked")
    assert any("interpretation from 1 rating," in n for n in stream(True)[0].notes)


def test_wide_ratings_and_fixed_exploration():
    from engine.modules.attention_steering.interpret_h3 import evolve, independent
    run = SimpleNamespace(settings=dict(ON, wide_interpret=True, manual_exploration=True,
                                        interpret_exploration=0.), seed=4)
    row = np.array([0., .35, .6, 1., 0., 0., 0., 0., 0.])
    for reward in (1, -1):
        plan = {}
        policy.choose(run, [], [{"reward": reward, "rows": {policy.ROW: row, policy.WIDE: row}}], plan=plan)
        np.testing.assert_allclose(plan["wide_direction"], [reward, 0., 0.])
    axis = torch.tensor([1., 0., 0.])
    assert torch.equal(evolve(axis, 12, 0.), axis)
    raw = torch.eye(6)[:, None, :]
    raw[3:] += raw[:3]
    torch.testing.assert_close(independent(raw)[:, 0], torch.eye(6))
    raw[3:] = raw[:3]
    assert not independent(raw)[3:].any()


def test_word_changes_reach_first_block_and_transfer(bench, monkeypatch):
    from dataclasses import replace
    from engine.modules.attention_steering import concepts
    monkeypatch.setattr(tiny_h3, "TEXT", replace(tiny_h3.TEXT, num_hidden_layers=12))
    bench.clip(bench.request({}))
    model = bench.model()
    calls = []
    settings = dict(ON, wide_interpret=True, favorites=True, motion_taste=True)
    with model.denoiser.blocks[0].register_forward_pre_hook(lambda m, args: calls.append(args[0].clone())):
        plain = send(bench, settings)[0]
        made, data, pending, _ = send(bench, dict(settings, concepts=True))
    assert len(calls) == 8 and not same(plain, made)
    assert len(data[concepts.KEYS]) >= 3
    assert len(np.unique(data[concepts.DELTAS], axis=0)) >= 3
    for before, after in zip(calls[:4], calls[4:]):
        assert torch.equal(before[0], after[0])
        assert (before != after).any(-1).sum() >= 3
    learning.finish("first", pending, {"captures": made.captures})
    taste.rate("first", "liked")
    request = bench.request({"attention_steering": dict(settings, concepts=True, manual_exploration=True,
                                                        interpret_exploration=0.)}, prompt="a fox near a lake")
    manifest, _, _ = learning.prepare({**request, "taste": {"key": "fox"}})
    assert list(manifest["learned"]["attention_steering"]["concepts"]) == [str(next(concepts.words("fox"))[0])]
    assert any("words varied 1 (1 guided by ratings)" in n for n in bench.clip(manifest).notes)


def test_word_stream(bench):
    from engine.modules.attention_steering import concepts
    settings = dict(ON, concepts=True, evolve_chunks=True, favorites=True, motion_taste=True)
    request = bench.request({"attention_steering": settings, "streaming": {"enabled": True,
                            "timed": "1: a bird flies", "continue_wording": True}})
    manifest, _, _ = learning.prepare({**request, "taste": {"key": "fox"}})
    made = bench.clip(manifest)
    ids = learning.decode_array(made.captures["attention_steering"][concepts.KEYS])
    assert len(ids) == len(set(ids))
    assert {k for k, _ in concepts.words("fox bird")} <= set(ids)
    assert any("18 observations, one clip, varying direction" in n for n in made.notes)


def test_word_feedback_separates_opposite_directions():
    from engine.modules.attention_steering import concepts
    run = SimpleNamespace(prompt="camera turns", seed=0)
    keys = np.array([k for k, _ in concepts.words(run.prompt)])
    data = {concepts.KEYS: keys, concepts.DELTAS: np.array([[.5, 0., 0.], [-.5, 0., 0.]])}
    for sign in (1, -1):
        result = concepts.choose(run, [({"rows": data}, None)], [sign], policy.memories([1.]), 0.)
        assert sign * result[str(keys[0])][0][0] > 0 > sign * result[str(keys[1])][0][0]
    assert not concepts.choose(run, [], [], policy.memories([]), 0.)


def test_combined_controls_reach_h3_independently(bench, monkeypatch):
    from dataclasses import replace
    from .test_motion_taste import records
    monkeypatch.setattr(tiny_h3, "TEXT", replace(tiny_h3.TEXT, num_hidden_layers=12))
    rows = records(8)
    for row in rows:
        row["reward"] = 1
    monkeypatch.setattr(taste.Handle, "rows", lambda self, kind: rows)
    settings = dict(ON, favorites=True, motion_taste=True, wide_interpret=True, concepts=True, evolve_chunks=True)
    bench.clip(bench.request({}))
    calls = []

    def execute(options):
        calls.clear()
        request = bench.request({"attention_steering": options, "streaming": {"enabled": True}})
        manifest, _, _ = learning.prepare(request)
        with bench.model().denoiser.blocks[0].register_forward_pre_hook(lambda m, args: calls.append(args[0].clone())):
            made = bench.clip(manifest)
        return made, list(calls)

    full, original = execute(settings)
    assert any("2 favorite directions" in n and "motion taste example" in n for n in full.notes)
    assert len(original) == 8
    for control in ("favorites", "motion_taste", "wide_interpret", "concepts", "evolve_chunks"):
        other, changed = execute(dict(settings, **{control: False}))
        start = 4 if control == "evolve_chunks" else 0
        assert all(not torch.equal(original[i], changed[i]) for i in range(start, 8)), control
        assert not torch.equal(full.latents[start//2], other.latents[start//2]), control


def test_reader_online_training(bench, tmp_path):
    from engine.modules.attention_steering import adapter
    settings = dict(ON, reader_adapter=True)
    plain = send(bench, ON)[0]
    bench.model()
    calls = []
    with bench.model().denoiser.blocks[0].register_forward_pre_hook(lambda m, args: calls.append(args[0].clone())):
        send(bench, ON)
        made, data, pending, _ = send(bench, settings)
    assert len(calls) == 8 and not same(plain, made)
    for before, after in zip(calls[:4], calls[4:]):
        assert torch.equal(before[0], after[0])
        assert not torch.equal(before, after)
    assert same(made, send(bench, settings)[0])
    assert same(plain, send(bench, ON)[0])
    assert data[adapter.ROW].shape == (8, 8)
    learning.finish("reader", pending, {"captures": made.captures})

    def plan(key="fox"):
        req = bench.request({"attention_steering": dict(settings, manual_exploration=True, interpret_exploration=0.)})
        manifest, _, _ = learning.prepare({**req, "taste": {"key": key}})
        return manifest, manifest["learned"]["attention_steering"]["reader_adapter"]

    assert not plan()[1]["count"]
    sizes = []
    for grade in (None, "great", "exceptional"):
        taste.rate("reader", "liked", grade=grade)
        manifest, result = plan()
        assert result["count"] == 1 and not np.any(result["trial"])
        sizes.append(np.linalg.norm(result["weights"]))
        assert "grade" not in taste.Handle("fox").rows("attention_steering")[0]
    assert 0 < sizes[0] < sizes[1] < sizes[2]
    trained = bench.clip(manifest)
    assert any("reader adapter" in n and "1 rated trial" in n for n in trained.notes)
    assert adapter.ROW not in trained.captures["attention_steering"]
    learned = manifest["learned"]["attention_steering"].pop("reader_adapter")
    without = bench.clip(manifest)
    assert same(trained, without) and learned["trust"] < 1e-6             # one rating can be luck: it sets the strength, not yet the direction
    manifest["learned"]["attention_steering"]["reader_adapter"] = dict(learned, trust=1.)
    assert not same(bench.clip(manifest), without)
    path = tmp_path / "reader.zip"
    taste.export_key("fox", path)
    taste.import_key("copy", path)
    assert plan("copy")[1] == result
    taste.clear_kind("copy", adapter.KIND)
    assert plan("copy")[1]["count"] == 0 and taste.counts("copy", "attention_steering") == (1, 0)
    taste.rate("reader", "disliked")
    assert np.sum(data[adapter.ROW] * np.asarray(plan()[1]["weights"])) < 0
    taste.rate("reader", None)
    assert not np.any(plan()[1]["weights"])


def test_reader_stream(bench):
    from engine.modules.attention_steering import adapter
    settings = dict(ON, reader_adapter=True, wide_interpret=True, favorites=True, concepts=True,
                    motion_taste=True, evolve_chunks=True)
    def run(on):
        request = bench.request({"attention_steering": dict(settings, reader_adapter=on),
                                 "streaming": {"enabled": True, "timed": "1: a bird flies"}})
        manifest, pending, _ = learning.prepare({**request, "taste": {"key": "fox"}})
        return bench.clip(manifest), pending
    plain, _ = run(False)
    made, pending = run(True)
    assert len(made.latents) == 4
    assert all(not torch.equal(plain.latents[i], made.latents[i]) for i in (0, 2))
    learning.finish("reader", pending, {"captures": made.captures})
    taste.rate("reader", "liked")
    assert taste.counts("fox", adapter.KIND) == (1, 0)


def test_reader_all_positive_preferences_and_scope():
    from engine.modules.attention_steering import adapter
    identity = adapter.scope({}, "once")
    rng = np.random.default_rng(45)
    rows = []
    # A synthetic preference for one particular input-output mapping. Even the
    # less preferred outcomes are liked, but the best receive a stronger grade.
    for _ in range(96):
        trial = rng.choice([-1., 1.], size=(8, 8)) * .2
        rows.append({"rows": {adapter.SCOPE: np.frombuffer(bytes.fromhex(identity), dtype=np.uint8),
                              adapter.ROW: trial}, "reward": 1,
                     "grade": "exceptional" if trial[0, 0] > 0 else "great"})
    learned, count = adapter.fit(rows, identity)
    assert count == 96 and 0 < learned[0, 0] and np.linalg.norm(learned) <= 2.001
    assert adapter.fit(rows, adapter.scope({}, "twice"))[1] == 0
    assert adapter.fit(rows, adapter.scope({"denoiser": {"sha256": "b"*64}}, "once"))[1] == 0
    uniform = adapter.fit([dict(row, grade="great") for row in rows], identity)[0]
    assert learned[0, 0] > uniform[0, 0]
