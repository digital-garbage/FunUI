from types import SimpleNamespace

import numpy as np
import torch

from backend.hooks import RunHooks
from engine.modules.attention_steering import PHASES, client, context, policy, server


def key(seed=1, spoken="Forest", gain=1., media=None):
    saved = {}
    manifest = {"seed": seed, "inputs": {"media": media},
                "learned": {"attention_steering": {"gains": [gain]*36}}}
    context.match(SimpleNamespace(values={"sampling_manifest": manifest, "spoken": spoken},
                                  capture=saved.__setitem__, learned={}))
    return saved.get("match_v1")


def test_matched_vote_changes_choice_and_reverses():
    assert torch.equal(key(), key(gain=.5))
    assert not torch.equal(key(), key(spoken="Mountain"))
    assert not torch.equal(key(), key(seed=2))
    assert key(media={"image": [{}]}) is None
    assert not torch.equal(key(), key(media={"image": [{"sha256": "a"*64}]}))
    rows = [{"reward": vote, "rows": {"focus": np.array([p, .03]), "match_v1": key().numpy()}}
            for vote, p in ((1, .03), (-1, .06))]

    def select():
        return policy.select(rows, (.06, .03), [1.]*36, client.feedback)

    assert select()[0] == (.051, .03) and select()[3] == 1
    rows[0]["reward"] = -1
    assert select()[0] == (.06, .03) and select()[3] == 0


def test_predictor_requires_out_of_sample_signal():
    x = np.array([policy.features((p, .03), [1.]*36, PHASES[0]) for p in [-.06, .06]*24])
    y = x[:, 0].copy()
    predict = policy.predictor(x, y)
    assert predict(x[0]) < 0 < predict(x[1])
    y[-12:] *= -1
    assert policy.predictor(x, y) is None
    assert policy.predictor(x[:12], y[:12]) is None


def test_timing_votes_and_actual_query_changes():
    rows = [{"reward": vote, "rows": {"focus": np.array([.03, .03]), "phases_v1": np.array(schedule)}}
            for vote, schedule in [(1, PHASES[5]), (-1, PHASES[0])]*4]
    _, phases, _, _ = policy.select(rows, (.03, .03), [1.]*36, client.feedback)
    assert phases == (1., 1.25, 1.)
    hooks = RunHooks()
    hooks.state.steps = 3
    saved = {}
    server.sample(SimpleNamespace(hooks=hooks, learned={"phases": phases}, values={},
                                  capture=saved.__setitem__, note=lambda _: None))
    attend = hooks.wrap("attention", lambda q, k, v, info: q)
    layout = SimpleNamespace(signature=(2, 2, 2, 2, 0), segments=[(0, 2, "text"), (2, 10, "video")])
    q, k = torch.randn(2, 1, 2, 10, 32, generator=torch.Generator().manual_seed(7))
    for i, gain in enumerate(phases):
        hooks.state.step = i
        out = attend(q, k, k, {"block_index": 11, "layout": layout})
        assert torch.allclose(out, server.steer(q, k, layout, .03*gain, .03*gain))
        assert torch.equal(out, server.steer(q, k, layout, .03, .03)) == (i != 1)
        hooks.stepper()["step_after"][0](i, None, None)
    assert saved["phases_v1"].tolist() == list(phases)


def test_partly_applied_timing_is_not_learned_as_neutral():
    hooks = RunHooks()
    hooks.state.steps = 3
    saved = {}
    server.sample(SimpleNamespace(hooks=hooks, learned={"phases": PHASES[5]}, values={},
                                  capture=saved.__setitem__, note=lambda _: None))
    attend = hooks.wrap("attention", lambda q, k, v, info: q)
    layout = SimpleNamespace(signature=(2, 2, 2, 2, 0), segments=[(0, 2, "text"), (2, 10, "video")])
    q, k = torch.randn(2, 1, 2, 10, 32, generator=torch.Generator().manual_seed(7))
    for i in range(3):
        hooks.state.step = i
        # Identical keys leave no direction to steer along, so step 1 is rejected.
        attend(q, torch.ones_like(k) if i == 1 else k, k, {"block_index": 11, "layout": layout})
        hooks.stepper()["step_after"][0](i, None, None)
    assert saved["phases_v1"].tolist() == [1., -1., 1.]
    neutral = {"reward": 1, "rows": {"focus": np.array([.03, .03]), "phases_v1": np.array(PHASES[0])}}
    partial = {"reward": -1, "rows": {"focus": np.array([.03, .03]), "phases_v1": saved["phases_v1"].numpy(),
                                      "match_v1": key().numpy()}}
    liked = {"reward": 1, "rows": {"focus": np.array([.06, .03]), "match_v1": key().numpy()}}
    # The partial clip must not form a contrast with a matching one.
    assert policy.select([neutral, liked, partial], (.03, .03), [1.]*36, client.feedback)[3] == 0


def test_full_window_can_explore_and_then_reuse():
    rows = [{"prompt_id": str(i), "reward": 1,
             "rows": {"focus": np.array([.03, .03]), "phases_v1": np.array(PHASES[0])}}
            for i in range(2000)]
    first = policy.select(rows, (.03, .03), [1.]*36, client.feedback)[1]
    assert first != PHASES[0]
    rows[-1]["rows"]["phases_v1"] = np.array(first)
    for i in range(10):
        rows[-1]["prompt_id"] = str(2000+i)
        if policy.select(rows, (.03, .03), [1.]*36, client.feedback)[1] == PHASES[0]:
            break
    else:
        raise AssertionError("Full history forced continuous exploration")


def test_contrasts_require_same_ideas_in_same_order():
    rows = [{"reward": vote, "rows": {"focus": np.array([p, .03]), "match_v1": key().numpy()}}
            for vote, p in ((1, .03), (-1, .06))]

    def contrasts():
        return policy.select(rows, (.06, .03), [1.] * 36, client.feedback)[-1]

    rows[0]["rows"]["ideas_had_v1"] = np.arange(16, dtype=np.uint8)
    assert contrasts() == 0
    rows[1]["rows"]["ideas_had_v1"] = np.arange(16, dtype=np.uint8)[::-1]
    assert contrasts() == 0
    rows[1]["rows"]["ideas_had_v1"] = np.arange(16, dtype=np.uint8)
    assert contrasts() == 1
