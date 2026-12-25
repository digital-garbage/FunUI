from types import SimpleNamespace

import numpy as np
import pytest
import torch

from backend.hooks import RunHooks
from client import taste
from core import log_policy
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
    marks = taste._marks(faults, {"words": "kite kite", "positions": {"kite": [[0, 1], 2]}})
    assert correction.spans(values, [key], marks["positions"]) == [(key, [0, 1])]
    assert "positions" not in taste._marks(faults, {"words": "kite", "positions": {"kite": [[0, 2], 2]}})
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
            def share(a, b):
                return ((a[:, :, 3::4] @ b.transpose(-1, -2))/32**.5).softmax(-1)[..., 2].mean()
            assert share(x, keys) > share(q, k)
            assert torch.equal(vals, v) == (i != 1 or block != 25)
        hooks.stepper()["step_after"][0](i, None, None)
    assert {"paths_v1", "terms_k1", "cells_v1"} <= saved.keys()
    assert saved["blocks_v1"][disabled-10] == 0
    # The push away from the prompt did not run, so the ratings must not see it.
    assert saved["focus"].tolist() == pytest.approx([0., .03])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_marked_words_are_boosted_in_every_steered_block_and_only_in_their_own_prompt(dtype):
    layout = SimpleNamespace(signature=(3, 2, 8, 8, 0), segments=[(0, 3, "text"), (3, 35, "video")])
    q, k, v = torch.randn(3, 1, 2, 35, 32, generator=torch.Generator().manual_seed(1)).to(dtype)
    q[..., 0] += 3
    hooks, saved, notes = RunHooks(), {}, []
    hooks.state.steps = 2
    values = dict(spoken="Blue kite", text_tags=torch.ones(3), prompt_offsets=lambda: (1, [(0, 4), (4, 9)]))
    key = correction.spans(values, [])[-1][0]
    server.sample(SimpleNamespace(hooks=hooks, learned=dict(correction=dict(words=[key])), values=values,
                                  capture=saved.__setitem__, note=notes.append))
    attend = hooks.wrap("attention", lambda q, k, v, info: k)

    def boosted(block, layout=layout):
        out = attend(q, k, v, dict(block_index=block, layout=layout))
        assert out.dtype == dtype and torch.equal(out[:, :, [0, 1, *range(3, 35)]], k[:, :, [0, 1, *range(3, 35)]])
        return not torch.equal(out, k)

    for i in range(2):
        hooks.state.step = i
        assert [b for b in range(50) if boosted(b)] == list(range(10, 46))
        if i == 0:
            values["own_prompt"] = False
            assert not boosted(20)
            values["own_prompt"] = True
            hooks.state.probing = True
            assert not boosted(20)
            hooks.state.probing = False
        hooks.stepper()["step_after"][0](i, None, None)
    assert "marked words boosted in 72 attention calls" in notes[-1]


def test_boost_works_with_the_other_features_on_the_real_model():
    from backend.modules import ModuleRun
    from backend.sampling import schedules, steppers
    from engine.models.h3.text_encoder import H3Conditioning
    from engine.modules.attention_temperature import server as randomizer
    from engine.modules.block_map.tests.test_block_map import tiny_h3
    from engine.modules.two_stage.server import Stages

    net = tiny_h3(blocks=12)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(2)), torch.ones(4, dtype=torch.long))
    shapes = [torch.Size([1, 8, 3, 8, 12]), torch.Size([1, 6, 2, 5])]
    grid = schedules.h3_refine(net.sampling, 5)

    def generate(mark, staged, spread):
        hooks, notes = RunHooks(), []
        hooks.state.steps = 5
        values = dict(spoken="Blue kite", text_tags=cond.token_tags, prompt=cond.embeds,
                      prompt_offsets=lambda: (2, [(0, 4), (4, 9)]))
        learned = dict(prompt=.03, temporal=.03)
        if mark:
            learned["correction"] = dict(words=[correction.spans(values, [])[-1][0]])
        server.sample(SimpleNamespace(hooks=hooks, learned=learned, values=values,
                                      capture=lambda *_: None, note=notes.append))
        if spread:
            randomizer.sample(ModuleRun("attention_temperature", {"enabled": True, "amount": .5, "blocks": "10-11"}, hooks, None,
                                        model=net, learned={}, captures={}))
        stages = Stages({"steps": 3, "refine_steps": 2, "size": .5}, lambda _: None) if staged else None
        video, audio = net.denoise(cond, shapes, 3, grid, steppers.h3_detail, hooks.stepper(), torch.device("cpu"),
                                   wrap=hooks.wrap, state=hooks.state, run_hooks=hooks, stages=stages, note=lambda _: None)
        assert torch.isfinite(video).all() and torch.isfinite(audio).all()
        return video, notes[-1]

    for staged in (False, True):
        for spread in (False, True):
            plain, _ = generate(False, staged, spread)
            boosted, note = generate(True, staged, spread)
            assert "Steering applied" in note and "boosted in 0 " not in note
            assert not torch.equal(plain, boosted)


def test_clip_with_only_a_word_boost_teaches_no_amount():
    layout = SimpleNamespace(signature=(3, 2, 8, 8, 0), segments=[(0, 3, "text"), (3, 35, "video")])
    q, k, v = torch.randn(3, 1, 2, 35, 32, generator=torch.Generator().manual_seed(1))
    q[..., 0] += 3
    k[:, :, 19:] = k[:, :, 3:19]  # a still picture leaves nothing to steer along
    hooks, saved, notes = RunHooks(), {}, []
    hooks.state.steps = 1
    values = dict(spoken="Blue kite", text_tags=torch.ones(3), prompt_offsets=lambda: (1, [(0, 4), (4, 9)]))
    key = correction.spans(values, [])[-1][0]
    server.sample(SimpleNamespace(hooks=hooks, learned=dict(prompt=.06, temporal=.06, correction=dict(words=[key])),
                                  values=values, capture=saved.__setitem__, note=notes.append))
    hooks.wrap("attention", lambda q, k, v, info: k)(q, k, v, dict(block_index=20, layout=layout))
    hooks.stepper()["step_after"][0](0, None, None)
    assert log_policy.steering_report(notes[-1]) and "only to the marked words" in notes[-1]
    assert saved["focus"].tolist() == [0., 0.]
    assert saved["blocks_v1"].tolist() == [-1.] * 36
    rows = [dict(reward=1, rows=dict(focus=saved["focus"].numpy(), joint_v1=np.array([7, 8])))]*4
    assert client.choose(rows) == client.choose([])
    assert not preferences.recipes(rows)
    assert policy.select(rows, (.06, .03), [1.]*36, client.feedback)[0] == (.06, .03)


def test_approved_region_is_unchanged():
    v = torch.ones(1, 1, 32, 2)
    saved = {}
    plan = dict(cell=0, direction=[1., 0.], preferred=.5)
    assert torch.equal(correction.suppress(v, (0, 32), (2, 8, 8), plan, saved), v)
    assert saved["suppressed"] == 0


def test_a_weighted_phrase_goes_with_steering_and_marked_words():
    from backend import attention
    from engine.modules.prompt_markup import server as markup
    layout = SimpleNamespace(signature=(3, 2, 8, 8, 0), segments=[(0, 3, "text"), (3, 35, "video")])
    q, k, v = torch.randn(3, 1, 2, 35, 32, generator=torch.Generator().manual_seed(1))
    q[..., 0] += 3
    values = dict(spoken="Blue kite", text_tags=torch.ones(3), prompt_offsets=lambda: (1, [(0, 4), (4, 9)]),
                  placed=dict(base=1, length=3, spans=[(0, 1, 1.5)]))
    key = correction.spans(values, [])[-1][0]

    def generate(weighted, block=20):
        hooks, notes = RunHooks(), []
        hooks.state.steps = 1
        run = SimpleNamespace(hooks=hooks, learned=dict(prompt=.06, temporal=.06, correction=dict(words=[key])), values=dict(values),
                              capture=lambda *_: None, note=notes.append)
        if weighted:
            markup.prepare(run)
        server.sample(run)
        inner = []
        hooks.add("attention", lambda call, q, k, v, info: (inner.append((q, k, info.get("key_bias"))), call(q, k, v, info))[1])
        out = hooks.wrap("attention", attention.sdpa)(q, k, v, dict(block_index=block, layout=layout))
        hooks.stepper()["step_after"][0](0, None, None)
        return out, inner[0], notes[-1], run

    plain, (steered, raised, none), _, _ = generate(False)
    both, (q2, k2, bias), note, run = generate(True)
    assert none is None and torch.equal(q2, steered) and torch.equal(k2, raised) and not torch.equal(q2, q)
    assert torch.equal(both, torch.nn.functional.scaled_dot_product_attention(steered, raised, v, attn_mask=bias))
    assert not torch.equal(both, plain) and "Steering applied" in note
    # Another prompt of a streamed clip has other words at these places.
    run.values["own_prompt"] = False
    seen = []
    run.hooks.wrap("attention", lambda q, k, v, info: seen.append(info.get("key_bias")))(q, k, v, dict(block_index=20, layout=layout))
    assert seen == [None]


def test_a_failure_in_steering_costs_the_steering_not_the_clip(monkeypatch):
    layout = SimpleNamespace(signature=(3, 2, 8, 8, 0), segments=[(0, 3, "text"), (3, 35, "video")])
    q, k, v = torch.randn(3, 1, 2, 35, 32, generator=torch.Generator().manual_seed(1))
    hooks, saved, notes = RunHooks(), {}, []
    hooks.state.steps = 1
    server.sample(SimpleNamespace(hooks=hooks, learned=dict(prompt=.06, temporal=.06), values={},
                                  capture=saved.__setitem__, note=notes.append))

    def broken(*_):
        raise RuntimeError("out of room")
    monkeypatch.setattr(server, "steer", broken)
    attend = hooks.wrap("attention", lambda q, k, v, info: q)
    assert all(attend(q, k, v, dict(block_index=b, layout=layout)) is q for b in (20, 21))
    hooks.stepper()["step_after"][0](0, None, None)
    assert not saved and len(notes) == 1 and "out of room" in notes[0]
    assert log_policy.steering_report(notes[0]), "the runner does not call it unconfirmed on top"
