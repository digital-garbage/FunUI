from types import SimpleNamespace

import numpy as np
import pytest
import torch

from backend.hooks import RunHooks
from client import taste
from engine.modules.attention_steering import ID, adherence, correction, server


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
