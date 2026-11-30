"""The explorer end to end without a model: drawn on this computer, applied on the server, kept, rated, learned."""

import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from backend.hooks import RunHooks
from backend.modules import Stations
from client import learning, taste
from engine.modules.attention_bandit import server


@pytest.fixture(autouse=True)
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(taste, "ROOT", tmp_path / "taste")


def manifest(**settings):
    return {"plan": [{"module": "attention_bandit", "station": "sample"}], "inputs": {"prompt": "a fox"},
            "settings": {"attention_bandit": {"enabled": True, "blocks": "0-3", **settings}},
            "taste": {"key": "fox", "freeze": False}}


def installed():
    from backend.modules import feature_modules
    return {k: v for k, v in feature_modules().items() if k == "attention_bandit"}


LAYOUT = types.SimpleNamespace(segments=[(0, 4, "text"), (4, 20, "video"), (20, 24, "audio")])


def attend(hooks, block, q):
    seen = {}

    def inner(q2, k2, v2, info):
        seen.update(q=q2, k=k2)
        return q2
    hooks.wrap("attention", inner)(q, q.clone(), q.clone(), {"block_index": block, "layout": LAYOUT})
    return seen


def run_server(sent, prompt=None):
    stations = Stations(sent, installed())
    hooks = RunHooks()
    hooks.state.steps = 1
    stations.join("sample", types.SimpleNamespace(), hooks, model=None,
                  values={"prompt": prompt if prompt is not None else torch.randn(5, 8)})
    return stations, hooks


def test_without_a_taste_key_the_explorer_is_taken_out_and_says_why():
    m = manifest()
    m.pop("taste")
    sent, pending, notes = learning.prepare(m, {"attention_bandit": "Attention explorer"})
    assert sent["plan"] == [] and "attention_bandit" not in sent["settings"]
    assert any("Taste key" in n for n in notes) and not pending["kinds"]


def test_the_draw_travels_in_the_request_and_the_server_applies_exactly_it(monkeypatch):
    sent, pending, notes = learning.prepare(manifest(regions=False, prompt_focus=False))
    got = sent["learned"]["attention_bandit"]
    assert set(got["factors"]) == {"0", "1", "2", "3"} and "taste" not in sent
    got["factors"]["1"] = [2.0, 1.0]                         # say the draw made block 1 looser by 2x
    stations, hooks = run_server(sent)
    q = torch.randn(1, 2, 24, 4)
    assert torch.allclose(attend(hooks, 1, q)["q"], q / 2.0)
    assert torch.equal(attend(hooks, 7, q)["q"], q)          # a block nobody named is untouched
    assert "cond" in stations.captures["attention_bandit"]


def test_regions_prompt_and_sound_touch_only_their_rows():
    sent, _p, _n = learning.prepare(manifest())
    got = sent["learned"]["attention_bandit"]
    got["factors"] = {"0": [1.0, 1.5]}
    got["regions"] = [1.0, 1.0, 1.0, 1.0, 2.0]               # only the sound's rows ask differently
    _s, hooks = run_server(sent)
    q = torch.randn(1, 2, 24, 4)
    seen = attend(hooks, 0, q)
    assert torch.equal(seen["q"][:, :, :20], q[:, :, :20]) and torch.allclose(seen["q"][:, :, 20:], q[:, :, 20:] / 2)
    assert torch.allclose(seen["k"][:, :, :4], q[:, :, :4] * 1.5) and torch.equal(seen["k"][:, :, 4:], q[:, :, 4:])
    sent["learned"]["attention_bandit"].update(factors={"0": [2.0, 1.0]}, regions=[1.0] * 5, sound=False)
    _s, hooks = run_server(sent)
    seen = attend(hooks, 0, q)
    assert torch.allclose(seen["q"][:, :, :20], q[:, :, :20] / 2) and torch.equal(seen["q"][:, :, 20:], q[:, :, 20:])


def test_a_finished_run_waits_for_its_rating_and_the_rating_teaches_the_next_draw():
    sent, pending, _n = learning.prepare(manifest())
    stations, _h = run_server(sent)
    learning.finish("job1", pending, {"captures": stations.captures})
    assert learning.known_cond("a fox") is not None             # the next run of this prompt knows it
    assert taste.rate("job1", "liked")["recorded"] == ["attention_bandit"]
    rows = taste.Handle("fox").rows("attention_bandit")
    assert len(rows) == 1 and {"arms", "sig", "spread", "cond"} <= set(rows[0]["rows"])
    sent2, _p, notes = learning.prepare(manifest())
    assert any("1 rated runs (1 liked, 0 disliked), 1 of them this prompt" in n for n in notes)


def test_a_request_with_no_draw_is_refused_by_name():
    m = manifest()
    with pytest.raises(Exception, match="carries no draw"):
        run_server(m)


def test_layout_push_is_fixed_per_mode_and_a_set_share():
    x = torch.randn(3, 16)
    a, b = server.layout_push(x, 2, 0.1), server.layout_push(x, 2, 0.1)
    assert torch.equal(a, b) and not torch.equal(server.layout_push(x, 3, 0.1), a)
    assert abs(float(torch.linalg.vector_norm(a - x) / torch.linalg.vector_norm(x)) - 0.1) < 1e-4
