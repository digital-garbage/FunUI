"""Known motion fields, real sparse feature matching and the H3 request path."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from client import learning, taste
from core.terms import signature
from engine.models.h3 import server as h3
from engine.modules.attention_steering import interpretation, motion_taste as mt, trajectory
from engine.tests import tiny_h3


def track(field):
    rows = np.zeros((3, 6, 4, 110), dtype=np.float16)
    rows[..., 74:] = 1
    rows[..., 2:74] = np.broadcast_to(field, (4, 36, 2)).reshape(4, 72)
    return rows


def test_global_and_local_are_separate_and_keep_rhythm():
    grid = mt.GRID
    field = [.2, -.4] + .3 * grid + .2 * grid[:, ::-1] * [-1, 1]
    action = np.broadcast_to(field, (4, 36, 2)).copy()
    action[[0, 2], 12:20, 1] += .8
    blank = track(field) * 0
    result, ok = mt.describe(np.stack([track(field), track(action), blank]))
    assert ok.tolist() == [True, True, False]
    np.testing.assert_allclose(result[0, :, :4], np.tile([.2, -.4, .3, .2], (4, 1)), atol=.002)
    assert abs(result[0, :, 4:]).max() < .002
    np.testing.assert_allclose(result[1, :, :4], result[0, :, :4], atol=.03)
    assert np.all(result[1, [0, 2], 6] > .3) and np.all(result[1, [1, 3], 6] < .002)


def test_feature_probe_sees_camera_and_foreground_moving_together():
    frame = torch.randn(16, 16, 64, generator=torch.Generator().manual_seed(123))
    layout = SimpleNamespace(signature=(0, 2, 32, 32, 0), segments=[(0, 512, "video")])
    grid = trajectory.sites(layout, "cpu")

    def observe(other):
        v = torch.cat([frame.flatten(0, 1), other.flatten(0, 1)])
        return trajectory.measure(v[None, None], grid).numpy()

    pan = frame.roll(1, 1)
    moving = pan.clone()
    moving[4:12, 4:12] = pan[4:12, 4:12].roll(1, 0)
    picked = np.stack([observe(frame), observe(pan), observe(moving)])
    result, ok = mt.describe(np.tile(picked[:, None, None], (1, 3, 6, 1, 1)))
    assert ok.all()
    assert np.abs(result[0]).max() < .005
    assert np.all(result[1:, :, 1] > .9)
    assert result[1, :, 6].max() < .01 and result[2, :, 6].min() > .15


def records(size=36, local=False):
    rows = []
    for i in range(size):
        sign = (-1.)**i
        field = np.zeros((36, 2))
        field[:9 if local else 36, 1] = sign
        data = {interpretation.ROW: np.array([0., .35, .6, sign, 0., 0., 0., 0., 0.]),
                "text_dials_v1": np.zeros(3), "focus": np.zeros(2), "terms_v1": signature(f"garden {i//6}"),
                "motion_v1": track(field)}
        rows.append({"rows": data, "reward": 1 if sign > 0 else -1})
    return rows


def choose(rows, seed=11, enabled=True, exploration=.8):
    run = SimpleNamespace(settings={"motion_taste": enabled, "manual_exploration": True, "interpret_exploration": exploration}, seed=seed)
    stats = {}
    plan = dict(text_dials=[0.]*3, prompt=0., temporal=0.)
    trial, _ = interpretation.choose(run, [], rows, stats=stats, plan=plan)
    return trial, stats.get("motion_taste")


@pytest.mark.parametrize("local", [False, True])
def test_transfer_across_prompts_and_reading_isolation(local):
    history = records(local=local)
    picked, what = choose(history)
    assert what == ("local" if local else "camera")
    assert picked[2] > .9 and choose(history)[0] == picked
    assert choose(history, exploration=0)[0] == choose(history, enabled=False, exploration=0)[0]
    for row in history:
        row["rows"][interpretation.ROW][0] = 2
    assert choose(history)[0] == choose([], enabled=False)[0]


def test_repeated_moves_do_not_erase_the_other_favorite():
    rows = records()
    for row in rows:
        row["reward"] = 1
    # Equal historical support, with the four most recent movements all to the right.
    rows = rows[1:8:2] + rows[8:] + rows[:8:2]
    draws = [choose(rows, seed)[0][2] for seed in range(80)]
    assert min(draws) < -.8 and max(draws) > .8
    assert sum(x < 0 for x in draws) > 40


def test_no_signal_or_bad_history_leaves_original_draw_untouched():
    rows = records()
    for row in rows:
        row["rows"]["motion_v1"] = track([0., 0.])
    rows[0]["rows"]["motion_v1"][0] = np.nan
    del rows[1]["rows"]["motion_v1"]
    assert choose(rows)[1] == "no motion in likes"
    assert choose(rows)[0] == choose(rows, enabled=False)[0]
    assert choose(rows[:8])[0] == choose(rows[:8], enabled=False)[0]


@pytest.mark.parametrize("size, label", [(1, "example camera"), (36, "camera")])
def test_registered_control_to_tiny_h3_and_back(tmp_path, monkeypatch, size, label):
    monkeypatch.setattr(h3, "H3", tiny_h3.TinyH3)
    monkeypatch.setattr(h3, "mp4_bytes", lambda *a, **k: b"")
    monkeypatch.setattr(taste, "ROOT", tmp_path / "taste")
    bench = tiny_h3.Bench(tmp_path)
    rows = records(size)
    monkeypatch.setattr(taste.Handle, "rows", lambda self, kind: rows)
    def send(on):
        settings = {"attention_steering": {"enabled": True, "interpret": True, "motion_taste": on}}
        manifest, _, _ = learning.prepare(bench.request(settings))
        return bench.clip(manifest)
    plain, guided = send(False), send(True)
    assert any(f"motion taste {label}" in n for n in guided.notes)
    assert not any("motion taste" in n for n in plain.notes)
    assert not torch.equal(plain.latents[0], guided.latents[0])
    assert torch.equal(plain.latents[0], send(False).latents[0])
    captures = guided.captures["attention_steering"]
    assert "motion_v1" in captures and interpretation.ROW in captures


def test_scene_only_direction_is_never_reported_as_predictive():
    rows = records(48)
    for i, row in enumerate(rows):
        row["rows"]["terms_v1"] = signature(f"room {i%8}")
    assert choose(rows)[1] == "example camera"


def test_fallback_needs_a_liked_move_and_respects_manual_exploration():
    rows = records(1, local=True)
    assert choose(rows)[1] == "example local"
    assert choose(rows)[0] == choose(rows)[0]
    assert choose(rows, exploration=0)[0] == choose(rows, enabled=False, exploration=0)[0]
    rows[0]["reward"] = -1
    assert choose(rows)[1] == "needs a like"
    assert choose(rows)[0] == choose(rows, enabled=False)[0]


def test_twenty_ratings_without_predictive_gain_try_liked_directions():
    rows = records(20)
    for row in rows:
        row["rows"]["motion_v1"] = track([0., .5])
    assert choose(rows)[1] == "example camera"
    guided = [choose(rows, seed)[0][2] for seed in range(40)]
    ordinary = [choose(rows, seed, enabled=False)[0][2] for seed in range(40)]
    assert np.mean(guided) > np.mean(ordinary)
    assert np.std(guided) > .001


def test_camera_and_local_need_independent_prediction_evidence():
    rng = np.random.default_rng(82)
    x = rng.normal(size=(48, 9))
    y = np.zeros((48, 4, 2, 4))
    y[:, :, 0, 0] = x[:, -1, None]
    y[:, :, 1, 0] = x[:, 1, None]
    gain = mt.validate(x, y.reshape(48, -1), np.ones(48), list(range(48)))
    assert gain[0] > .9 and gain[1] <= .1


def test_manual_dials_match_the_values_used_for_prediction(monkeypatch):
    settings = {"motion_taste": True}
    run = SimpleNamespace(settings=settings, seed=6, text_reading={"early": .8, "late": -.6})
    plan = dict(text_dials=[0., 0., -.25], prompt=.05, temporal=-.05)
    seen = []
    monkeypatch.setattr(mt, "select", lambda trial, current, *args: seen.append(current))
    interpretation.choose(run, [], [], plan=plan)
    assert seen[0][1:] == pytest.approx([.8, 0., -.6, .5, -.5])
