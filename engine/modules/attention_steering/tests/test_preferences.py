from types import SimpleNamespace

import numpy as np
import torch

from backend.hooks import RunHooks
from client import taste
from engine.modules.attention_steering import ID, client, context, logit_limit, preferences, server


def test_history_rolls_at_two_thousand_even_with_legacy_capture(tmp_path, monkeypatch):
    monkeypatch.setattr(taste, "ROOT", tmp_path)
    assert client.KEEP == 2000
    rows = [{"prompt_id": str(i), "reward": 1, "keep": 200,
             "rows": {"focus": np.array([.03, .03]), "mark": np.array(i)}} for i in range(2000)]
    rows[0]["rows"].pop("mark")
    taste._write(taste.kind_path("key", ID), {"rows": rows})
    taste.capture("key", ID, {"focus": [.01, .01]}, prompt_id="next", keep=200)
    assert taste.rate("next", "liked")["recorded"] == [ID]
    stored = taste.load("key", ID)["rows"]
    assert len(stored) == 2000 and stored[0]["prompt_id"] == "1"
    assert stored[-2]["rows"]["mark"] == 1999 and stored[-1]["keep"] == 2000
    assert taste.rate("1", "disliked")["updated"] == [ID]
    assert taste.load("key", ID)["rows"][0]["reward"] < 0


def test_different_blocks_can_prefer_opposite_gains():
    rows = []
    for i in range(24):
        gains = np.ones(36)
        if i % 2:
            gains[::2], gains[1::2] = 1.5, 0.
        rows.append({"rows": {"blocks_v1": gains}, "reward": 1 if i % 2 else -1})
    plan = preferences.blocks(rows)
    assert plan == preferences.blocks(rows)
    assert plan[::2].count(1.5) >= 10 and plan[1::2].count(0.) >= 10
    assert preferences.blocks(rows[:3]) is None


def test_actual_hook_gains_joint_recall_and_visual_capture():
    hooks = RunHooks()
    hooks.state.steps = 1
    hooks.state.video_of = lambda v: (v, None)
    saved = {}
    run = SimpleNamespace(hooks=hooks, values={"camera_key": 7}, note=lambda _: None,
                          capture=saved.__setitem__, learned={"gains": [0., .5, 1.5]+[1.]*33,
                          "recipes": {"7/8": [.05, .05]}})
    server.sample(run)
    run.values["layout_key"] = 8
    attend = hooks.wrap("attention", lambda q, k, v, info: q)
    layout = SimpleNamespace(signature=(2, 2, 2, 2, 0), segments=[(0, 2, "text"), (2, 10, "video")])
    q, k = torch.randn(2, 1, 2, 10, 32, generator=torch.Generator().manual_seed(7))
    for block, g in enumerate([0., .5, 1.5], 10):
        actual = attend(q, k, k, {"block_index": block, "layout": layout})
        expected = server.steer(q, k, layout, .035*g, .035*g)
        assert torch.allclose(actual, expected)
        assert torch.equal(actual, q) == (g == 0)
    hooks.stepper()["step_after"][0](0, None, torch.arange(96.).view(1, 2, 3, 4, 4))
    assert saved["blocks_v1"][:4].tolist() == [0., .5, 1.5, -1.]
    assert saved["joint_v1"].tolist() == [7, 8]
    assert saved["visual_v1"].shape == (96,)
    assert logit_limit(.36, .36) == 1.


def test_conditioning_contrast_preserves_reference_and_source():
    def observe(vector, directions):
        x = torch.tensor([[[7., 8.], vector]])
        values = dict(prompt=x, spoken="forest", text_tags=torch.tensor([0, 1]),
                      prompt_offsets=lambda: (1, [(0, 6)]))
        data = {}
        run = SimpleNamespace(values=values, capture=lambda k, v: data.update({k: v.numpy()}))
        context.condition(run, directions)
        return values, data

    rows = []
    for sign in [1, 1, -1, -1]:
        _, data = observe([1., float(sign)], {})
        data.update(joint_v1=np.array([5, 9]), focus=np.array([.06*sign, .03]),
                    visual_v1=np.array([1., float(sign)]))
        rows.append({"rows": data, "reward": sign})
    directions = preferences.semantics(rows)
    assert directions and not preferences.semantics(rows[:3])
    values, _ = observe([1., 0.], directions)
    assert values["prompt"][0, 1].tolist() == [1., 0.]
    assert values["steered_prompt"][0, 0].tolist() == [7., 8.]
    assert 0 < values["steered_prompt"][0, 1, 1] <= .0151
    history = [(tuple(r["rows"]["focus"]), client.feedback(r), {}) for r in rows]
    scores = preferences.visual(rows, history)
    assert scores[(.06, .03)] > 0 > scores[(-.06, .03)]
    assert preferences.recipes(rows)["5/9"] == [.06, .03]
    assert preferences.recipes(rows[2:], (-.06, .03))["5/9"] == [-.03, -.06]
    for r in rows[2:]:
        r["rows"]["focus"][0] = .06
    assert not preferences.recipes(rows)
