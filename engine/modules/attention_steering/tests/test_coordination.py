from types import SimpleNamespace

import numpy as np
import pytest
import torch

from backend.hooks import RunHooks
from client import taste
from engine.modules.attention_steering import adherence, client, correction, policy, preferences, server


def test_variability_is_not_recipe_failure():
    data = dict(focus=np.array([.06, .03]), joint_v1=np.array([7, 8]), blocks_v1=np.ones(36))
    rows = [dict(reward=-1, faults={"variability": "inconsistent"}, rows=data)]*8
    assert not preferences.recipes(rows, (.06, .03))
    assert preferences.blocks(rows) is None
    assert policy.select(rows, (.06, .03), [1.]*36, client.feedback)[0] == (.06, .03)


def test_predictor_can_veto_a_late_blend(monkeypatch):
    rows = [dict(reward=1, rows=dict(focus=np.array([.03, .03])))]*4
    monkeypatch.setattr(policy, "predictor", lambda x, y: lambda z: z[0])
    monkeypatch.setattr(policy, "recipes", lambda rows, pair: {"1/2": [-.06, .03], "3/4": [.06, .03]})
    approved = {}
    policy.select(rows, (.03, .03), [1.]*36, client.feedback, approved=approved)
    assert set(approved) == {"3/4"}


def test_marks_retire_only_after_matching_approvals_and_reactivate():
    faults = {"adherence": "missing"}
    marks = taste._marks(faults, {"words": "kite", "positions": {"kite": [1, 2]}})
    key, = marks["words"]
    complaint = dict(reward=-1, faults=faults, rows={}, marks=marks)
    rows = [complaint] + [dict(reward=1, rows={})]*100
    plan = adherence.corrections(rows)
    values = dict(spoken="kite kite", text_tags=torch.ones(2), prompt_offsets=lambda: (0, [(0, 4), (4, 9)]))
    assert correction.spans(values, plan["words"], plan["positions"]) == [(key, [1])]
    positive = dict(reward=1, rows=dict(terms_k1=np.pad([key], (0, 63)), scores_k1=np.ones(64)))
    assert adherence.corrections(rows+[positive]*5)["words"] == [key]
    assert not adherence.corrections(rows+[positive]*6)
    assert adherence.corrections(rows+[positive]*6+[complaint])["words"] == [key]


@pytest.mark.parametrize("disabled", [10, 25, 26])
def test_target_survives_negative_focus_and_disabled_blocks(disabled):
    layout = SimpleNamespace(signature=(3, 2, 8, 8, 0), segments=[(0, 3, "text"), (3, 35, "video")])
    q, k, v = torch.randn(3, 1, 2, 35, 32, generator=torch.Generator().manual_seed(1))
    q[..., 0] += 3
    hooks = RunHooks()
    hooks.state.steps = 3
    saved = {}
    values = dict(spoken="Blue kite", text_tags=torch.ones(3), prompt_offsets=lambda: (1, [(0, 4), (4, 9)]))
    key = correction.spans(values, [])[-1][0]
    gains = [1.]*36
    gains[disabled-10] = 0.
    plan = dict(words=[key], cell=5, direction=[1.]+[0.]*31)
    run = SimpleNamespace(hooks=hooks, learned=dict(prompt=-.2, temporal=.03, gains=gains, correction=plan),
                          values=values, capture=saved.__setitem__, note=lambda _: None)
    server.sample(run)
    attend = hooks.wrap("attention", lambda q, k, v, info: (q, k, v))
    for i in range(3):
        hooks.state.step = i
        for block in (10, 25, 26):
            x, keys, vals = attend(q, k, v, dict(block_index=block, layout=layout))
            if i == 1 and block == 25:
                def share(a, b):
                    return ((a[:, :, 3::4] @ b.transpose(-1, -2))/32**.5).softmax(-1)[..., 2].mean()
                assert share(x, keys) > share(q, k)
                assert not torch.equal(vals, v)
        hooks.stepper()["step_after"][0](i, None, None)
    assert {"paths_v1", "terms_k1", "cells_v1"} <= saved.keys()
    assert saved["blocks_v1"][disabled-10] == 0


def test_approved_region_is_unchanged():
    v = torch.ones(1, 1, 32, 2)
    saved = {}
    plan = dict(cell=0, direction=[1., 0.], preferred=.5)
    assert torch.equal(correction.suppress(v, (0, 32), (2, 8, 8), plan, saved), v)
    assert saved["suppressed"] == 0
