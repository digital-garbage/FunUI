from types import SimpleNamespace

import numpy as np
import pytest
import torch

from backend.hooks import RunHooks
from engine.modules.attention_steering import TRIALS, client, explorer, server, trajectory


def layout():
    return SimpleNamespace(signature=(2, 2, 32, 32, 0), segments=[(0, 2, "text"), (2, 514, "video")])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_sparse_motion_distinguishes_static_pan_and_local_motion(dtype):
    frame = torch.randn(16, 16, 64, generator=torch.Generator().manual_seed(51)).to(dtype)
    grid = trajectory.sites(layout(), "cpu")

    def observe(other):
        v = torch.cat((frame.new_zeros(2, 64), frame.flatten(0, 1), other.flatten(0, 1)))
        return trajectory.measure(v[None, None], grid)[0]

    assert observe(frame)[:74].abs().max() < .001
    pan = observe(frame.roll(1, 1))
    assert pan[1] > .99 and pan[2:74].abs().max() < .001
    local = frame.clone()
    local[4:12, 4:12] = local[4:12, 4:12].roll(1, 1)
    motion = observe(local)
    assert motion[:2].abs().max() < .001 and motion[2:74].abs().sum() > 5


def test_all_depths_are_observed_without_touching_finishers_or_audio():
    hooks, saved, notes = RunHooks(), {}, []
    hooks.state.steps = 5
    server.sample(SimpleNamespace(hooks=hooks, learned={}, values={"prompt": torch.ones(1, 2, 8)},
                                 note=notes.append, capture=saved.__setitem__))
    attend = hooks.wrap("attention", lambda q, k, v, info: q)
    q, k, v = torch.randn(3, 1, 2, 514, 32, generator=torch.Generator().manual_seed(4))
    for step in range(5):
        hooks.state.step = step
        for block in trajectory.BLOCKS:
            out = attend(q, k, v, {"layout": layout(), "block_index": block})
            if block == 48:
                assert out is q
        hooks.points["step_after"][0](step, None, None)
    assert saved["motion_v1"].shape == (3, 6, 4, 110)
    assert saved["cond"].shape == (8,)
    assert "motion samples 18/18" in notes[0]


def rated(pair, cond, reward=1, faults=None):
    return {"rows": {"focus": np.array(pair), "cond": cond}, "reward": reward, "faults": faults or {}}


def test_context_recall_and_variability_change_actual_choices():
    a, b = np.eye(2)
    first, second = TRIALS[:2]
    rows = [rated(first, a), rated(second, b), rated(second, a, -1), rated(first, b, -1)] * 3
    choice = client.choose(rows, a)
    np.testing.assert_allclose(choice, first, atol=.005)
    np.testing.assert_allclose(client.choose(rows, b), second, atol=.005)

    def travel(issue):
        history = []
        for _ in range(36):
            pair = client.choose(history, a)
            assert pair == client.choose(history, a)
            history.append(rated(pair, a, -1, {"variability": issue}))
        return np.abs(np.diff([r["rows"]["focus"] for r in history], axis=0)).mean()

    assert travel("repetitive") > 2 * travel("inconsistent")


def test_motion_transfer_requires_matching_context_and_independent_examples():
    a, b = np.eye(2)
    rows = [rated(pair, a) for pair in TRIALS[:3]]
    history = [(pair, client.feedback(r), {}) for pair, r in zip(TRIALS, rows)]
    for row in rows:
        track = np.zeros((3, 6, 4, 110), np.float16)
        track[..., 1] = 1
        row["rows"]["motion_v1"] = track
    rows[2]["rows"]["cond"] = b
    assert explorer.evidence(rows, history, a)[1] == pytest.approx([.25, .25, 0.])
    rows[1]["rows"]["motion_v1"] *= -1
    assert explorer.evidence(rows, history, a)[1] == [0.] * 3


def test_candidate_prior_uses_only_successful_pre_vote_predictions():
    a, b = np.eye(2)
    rows = [rated(TRIALS[0], a, (-1)**i) for i in range(12)]
    history = [(TRIALS[0], client.feedback(r), {}) for r in rows]
    for row in rows:
        forecast = np.full((13, 4), .5)
        forecast[0, 0] = float(row["reward"] > 0)
        forecast[1] = 1
        row["rows"].update(forecast_v1=forecast, baseline_v1=np.full(4, .5))
    assert not explorer.path_prior(rows[:-1], history[:-1], a, TRIALS)
    assert not explorer.path_prior(rows, history, b, TRIALS)
    correction = explorer.path_prior(rows, history, a, TRIALS)
    np.testing.assert_allclose(correction[TRIALS[0]], [.025, 0, 0, 0])
    for row in rows:
        row["rows"]["forecast_v1"][0, 0] = .5
    assert not explorer.path_prior(rows, history, a, TRIALS)


def test_continuous_learner_discovers_an_off_grid_preference():
    target = np.array([-.017, .043])
    assert min(np.linalg.norm(target-p) for p in (*TRIALS, *client.NEAR)) > .013
    rows = []
    for _ in range(64):
        pair = client.choose(rows)
        assert pair == client.choose(rows)
        assert max(map(abs, pair)) <= .08  # no positive votes outside the starting range
        assert not rows or not np.array_equal(rows[-1]["rows"]["focus"], pair)
        rows.append(rated(pair, None, 1 if np.linalg.norm(target-pair) < .013 else -1))
    assert sum(row["reward"] > 0 for row in rows[-16:]) >= 10


def test_off_grid_ratings_survive_float32_capture_and_replacement():
    rows = [rated((-.017, .043), None, 1) for _ in range(6)]
    for row in rows:
        row["rows"]["focus"] = row["rows"]["focus"].astype(np.float32)
    # Add a distant rejection so this is a refinement rather than a diversity probe.
    rows.append(rated((.05, -.04), None, -1))
    liked = client.choose(rows)
    assert np.linalg.norm(np.subtract(liked, (-.017, .043))) < .01
    for row in rows[:-1]:
        row["reward"] = -1
    assert client.choose(rows) != liked
    for row in rows[:-1]:
        row["reward"] = 1
    assert client.choose(rows) == liked


@pytest.mark.parametrize("axis, sign", [(0, -1), (0, 1), (1, -1), (1, 1)])
def test_outer_trials_expand_only_the_liked_control(axis, sign):
    pair = [.025, -.025]
    pair[axis] = sign * .06
    rows = [rated(pair, None) for _ in range(9)]
    for magnitude in (.08, .10, .12, .14, .16, .18, .20, .22, .24):
        choice = client.choose(rows)
        assert choice[axis] == sign * magnitude
        assert choice[1-axis] == pair[1-axis]
        rows.append(rated(np.array(choice, np.float32), None))
    assert max(map(abs, client.choose(rows))) <= .24
    rows[9]["reward"] = -1
    assert abs(client.choose(rows[:10])[axis]) <= .06


def test_no_likes_can_still_probe_beyond_initial_range():
    rows = [rated(TRIALS[0], None, -1) for _ in range(9)]
    assert max(map(abs, client.choose(rows))) == .08


@pytest.mark.parametrize("repeat", [1, 3])
def test_opposite_complaints_prefer_different_measured_motion(repeat):
    slow, fast = (-.06, .06), (.06, -.06)
    rows = []
    for pair, amount in [(slow, 0), (fast, 1), ((.03, .03), .5)]:
        track = np.zeros((3, 6, 4, 110), np.float16)
        assert explorer.motion_amount({"motion_v1": track}) is None
        track[..., 1] = amount
        track[..., 74:] = 1
        row = rated(pair, None, -1 if amount == .5 else 1)
        row["rows"]["motion_v1"] = track
        rows.extend([row] * repeat)
    for reason, expected in [("little", fast), ("excessive", slow)]:
        rows[-1]["faults"] = {"motion": reason}
        assert client.choose(rows, matched=True) == expected


def test_repeated_joint_rejection_is_local_and_reversible():
    from engine.modules.attention_steering.continuous import repeated_failures
    pair = TRIALS[0]
    bad = (pair, (1, 0, 1, 1), {"composition": "placement"})
    history = [bad, bad, (TRIALS[1], (1, 1, 1, 1), {})]
    assert repeated_failures(history, [1, 1, 1]) == [pair]
    assert not repeated_failures(history, [1, .1, 1])
    history.append((pair, (1, 1, 1, 1), {}))
    assert not repeated_failures(history, [1] * 4)
