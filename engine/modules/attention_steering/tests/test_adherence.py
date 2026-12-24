from types import SimpleNamespace

import numpy as np
import pytest
import torch

from backend.hooks import RunHooks
from client import taste
from engine.modules.attention_steering import ID, adherence, correction, idea_votes, server


def test_rating_marks_are_reversible(tmp_path, monkeypatch):
    monkeypatch.setattr(taste, "ROOT", tmp_path)
    taste.capture("test", ID, {"focus": [.03, .03]}, prompt_id="one")
    marks = {"words": "Blue kite", "cell": 4}
    taste.rate("one", "disliked", faults={"adherence": "both"}, marks=marks)
    row = taste.load("test", ID)["rows"][0]
    assert row["marks"]["cell"] == 4
    assert len(adherence.corrections([row])["words"]) == 2
    assert "kite" not in str(row)
    with pytest.raises(ValueError):
        taste.rate("one", "disliked", faults={"adherence": "extra"}, marks={"cell": 16})
    taste.rate("one", "liked")
    assert "marks" not in taste.load("test", ID)["rows"][0]


def test_inferred_targets_require_repeated_contrasts():
    rows = []
    for sign in [1, -1, 1, -1]:
        grid = np.ones((16, 4))
        grid[6, 0] = sign
        data = dict(cells_v1=grid, terms_k1=np.pad([12], (0, 63)), scores_k1=np.full(64, sign))
        rows.append(dict(rows=data, reward=sign, faults={} if sign > 0 else {"adherence": "both"}))
    assert not adherence.corrections(rows[:3])
    plan = adherence.corrections(rows)
    assert plan["words"] == [12] and plan["cell"] == 6 and plan["direction"][0] > .99
    rows[1]["marks"] = rows[3]["marks"] = {"cell": 8}
    assert "cell" not in adherence.corrections(rows)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_provider_receives_both_verified_corrections(dtype):
    hooks = RunHooks()
    hooks.state.steps = 3
    hooks.state.step = 1
    key = taste._marks({"adherence": "missing"}, {"words": "kite"})["words"]
    values = dict(spoken="Blue kite", text_tags=torch.tensor([0, 1, 1]),
                  prompt_offsets=lambda: (1, [(0, 4), (4, 9)]))
    plan = dict(words=key, cell=5, direction=[1.]+[0.]*31)
    saved = {}
    run = SimpleNamespace(hooks=hooks, learned={"correction": plan}, values=values,
                          capture=saved.__setitem__, note=lambda _: None)
    server.sample(run)
    attend = hooks.wrap("attention", lambda q, k, v, info: (q, k, v))
    layout = SimpleNamespace(signature=(3, 2, 8, 8, 0), segments=[(0, 3, "text"), (3, 35, "video")])
    q, k, v = torch.randn(3, 1, 2, 35, 32, generator=torch.Generator().manual_seed(17)).to(dtype)
    q[:, :, :, 0] += 4
    out, keys, vals = attend(q, k, v, {"block_index": 25, "layout": layout})
    assert torch.equal(keys[:, :, :2], k[:, :, :2]) and torch.equal(keys[:, :, 3:], k[:, :, 3:])
    shift = (out[:, :, 3:].float()*(keys[:, :, 2:3].float()-k[:, :, 2:3].float())).sum(-1)
    assert shift.mean() > 0

    def share(keys):
        logits = out[:, :, 3:].float() @ keys.float().transpose(-1, -2) / 32**.5
        return logits.softmax(-1)[..., 2].mean()

    assert share(keys) > share(k)
    changed = (vals != v).any(-1).nonzero().tolist()
    assert changed == [[0, 0, 8], [0, 0, 24]]
    assert vals[0, 0, 8, 0] > v[0, 0, 8, 0]
    hooks.stepper()["step_after"][0](2, None, None)
    assert saved["cells_v1"].shape == (16, 32) and key[0] in saved["terms_k1"]


def test_ambiguous_and_vision_tokens_skipped():
    values = dict(spoken="kite kite lake", text_tags=torch.tensor([1, 1, 0]),
                  prompt_offsets=lambda: (0, [(0, 4), (4, 9), (9, 14)]))
    assert not correction.spans(values, set())


def test_marked_words_reach_next_plan_after_reload_and_rerating(tmp_path, monkeypatch):
    import asyncio
    import json
    from aiohttp import web
    from client import rating_context, taste_routes
    from engine.modules.attention_steering import client

    monkeypatch.setattr(taste, "ROOT", tmp_path)
    text = "Blue kite"
    taste.capture("test", ID, {"focus": [.03, .03], "terms_v1": rating_context.signature(text)}, prompt_id="one")
    table = web.RouteTableDef()
    taste_routes.register(table, "")
    handler = next(route.handler for route in table if route.path.endswith("/rate"))

    def save(reason, marks=None):
        async def body():
            return dict(prompt_id="one", rating="disliked", faults={"adherence": reason}, marks=marks)
        response = asyncio.run(handler(SimpleNamespace(json=body)))
        assert response.status == 200
        taste._loaded.pop(taste.kind_path("test", ID), None)
        return json.loads(response.text)["saved_marks"]

    def plan():
        store = taste.Handle("test")
        return client.prepare(SimpleNamespace(taste=store, prompt=text, cond=None, note=lambda _: None))[0]

    assert save("both", {"words": "kite", "cell": 0}) == {"words": 1, "region": True}
    assert save("both") == {"words": 1, "region": True}
    assert save("missing") == {"words": 1, "region": False}
    learned = plan()
    assert not learned.get("directions")
    targets = learned["correction"]["words"]
    spans = correction.spans(dict(spoken=text, text_tags=torch.ones(2),
                                  prompt_offsets=lambda: (0, [(0, 4), (4, 9)])), targets)
    assert [idx for key, idx in spans if key in targets] == [[1]]
    assert save("missing", {"clear": True}) == {"words": 0, "region": False}
    assert "correction" not in plan()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_where_the_video_looks_at_an_idea_is_recorded(dtype):
    q, k = torch.zeros(2, 1, 2, 38, 8, dtype=dtype)
    k[:, :, 4, 0] = 1.                                       # the second idea
    q[:, :, 6 + 5, 0] = q[:, :, 6 + 16 + 5, 0] = 2.          # one place in both frames
    saved = {}
    correction.looked_at(q, k, (0, 6), (6, 38), (2, 8, 8), [(2, 4), (4, 6)], saved)
    seen = saved["ideas_at_v1"]
    assert seen.shape == (idea_votes.ROOM, 16) and seen[1].argmax() == 5 and int((seen != 0).sum()) == 1
    correction.looked_at(q, k, (0, 6), (6, 38), (2, 8, 8), [(2, 9)], untouched := {})
    assert not untouched


def test_ideas_only_leaves_everything_else_alone(monkeypatch):
    from engine.modules.attention_steering import associations
    hooks = RunHooks()
    hooks.state.steps, hooks.state.step = 3, 1
    key = taste._marks({"adherence": "missing"}, {"words": "kite"})["words"]
    values = dict(spoken="Blue kite", text_tags=torch.tensor([0, 1, 1]), prompt=torch.randn(1, 3, 32), prompt_offsets=lambda: (1, [(0, 4), (4, 9)]))
    seen, saved, notes = [], {}, []
    monkeypatch.setattr(associations, "add", lambda run: seen.append(run.learned) or run.values.update(idea_rows=[(2, 3)]) or [7])
    learned = {"prompt": .2, "temporal": .2, "gains": [1.5]*36, "correction": dict(words=key, cell=5, direction=[1.]+[0.]*31), "recipes": {"0/0": [.1, .1]},
               "ideas": {"clips": 1}}
    run = SimpleNamespace(hooks=hooks, learned=learned, values=values, settings={"enabled": True, "ideas_only": True, "force": True, "force_prompt": 8.},
                          capture=saved.__setitem__, note=notes.append)
    server.sample(run)
    attend = hooks.wrap("attention", lambda q, k, v, info: (q, k, v))
    layout = SimpleNamespace(signature=(3, 2, 8, 8, 0), segments=[(0, 3, "text"), (3, 35, "video")])
    given = torch.randn(3, 1, 2, 35, 32)
    for block in (10, 25, 45):
        assert all(torch.equal(a, b) for a, b in zip(attend(*given, {"block_index": block, "layout": layout}), given))
    hooks.stepper()["step_after"][0](2, None, None)
    assert seen[0]["ideas"] == {"clips": 1} and "steered_prompt" not in values
    assert saved["focus"].tolist() == [0., 0.] and saved["ideas_at_v1"][0].any()          # rated like any other clip, and marks still find the idea
    assert "only the added ideas" in notes[-1]


def test_ideas_only_sends_only_ideas(tmp_path, monkeypatch):
    from engine.modules.attention_steering import client
    monkeypatch.setattr(taste, "ROOT", tmp_path)
    run = SimpleNamespace(taste=taste.Handle("k"), prompt="A paper boat waits.", cond=None, note=lambda _: None, settings={"ideas_only": True, "force": True})
    plan, capture = client.prepare(run)
    assert list(plan) == ["ideas"] and "said_v1" in capture


def test_missing_ratings_tighten_the_pull_to_the_prompt(tmp_path, monkeypatch):
    from client import rating_context
    from engine.modules.attention_steering import MAX_RANGE, client
    missed, liked, broken = {"reward": -1., "faults": {"adherence": "missing"}}, {"reward": 1.}, {"reward": -1., "faults": {"quality": "artifacts"}}
    assert adherence.grip([]) == adherence.grip([liked]) == 0
    assert adherence.grip([missed]) < adherence.grip([missed, missed]) == adherence.grip([missed, missed, liked])
    assert adherence.grip([missed] * 20) == MAX_RANGE
    assert adherence.grip([missed, missed, broken]) < adherence.grip([missed, missed])
    assert adherence.grip([{"reward": -1., "faults": {"adherence": "extra"}}]) == 0

    monkeypatch.setattr(taste, "ROOT", tmp_path)
    def plan(prompt):
        return client.prepare(SimpleNamespace(taste=taste.Handle("test"), prompt=prompt, cond=None, note=lambda _: None))[0]
    for i in range(3):
        taste.capture("test", ID, {"focus": [-.03, .03], "terms_v1": rating_context.signature("Blue kite")}, prompt_id=str(i))
        taste.rate(str(i), "disliked", faults={"adherence": "missing"})
    assert plan("Blue kite")["prompt"] == pytest.approx(.18)
    assert plan("A train leaves the station")["prompt"] == pytest.approx(.09)
    for i in range(3):
        taste.rate(str(i), "liked")                                  # a changed rating takes it back
    assert plan("Blue kite")["prompt"] < .1
