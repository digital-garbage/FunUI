from types import SimpleNamespace

import pytest
import torch

from backend.hooks import RunHooks
from backend.modules import Stations, feature_modules
from backend.sampling import schedules, steppers
from client import learning, taste
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.attention_steering import ID, client, forced, logit_limit, server
from engine.modules.block_map.tests.test_block_map import tiny_h3

LAYOUT = SimpleNamespace(signature=(2, 3, 4, 4, 2), segments=[(0, 2, "text"), (2, 6, "audio"), (6, 18, "video")])


def push(prompt, previous, **more):
    return {"enabled": True, "force": True, "force_prompt": prompt, "force_previous": previous, **more}


def manifest(settings):
    return {"family": "h3", "model": {"files": {"denoiser": {"sha256": "b" * 64}}}, "inputs": {"prompt": "a boat"},
            "plan": [{"module": ID, "station": "sample"}], "settings": {ID: settings}}


def test_off_by_default_and_off_uses_the_learned_amounts():
    assert forced.amounts({"enabled": True, "force_prompt": 2.}) is None
    assert forced.amounts(None) is None
    assert forced.amounts(push(2., -1., force_sound=.5)) == (2., -1., .5) and forced.amounts(push(2., -1.)) == (2., -1., 0.)
    for bad in (8.1, float("nan")):
        with pytest.raises(ValueError):
            forced.amounts(push(bad, 0.))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("pair", [(2., 0.), (-2., 0.), (0., 2.), (0., -2.), (1., -2.), (8., 0.), (0., -8.), (-8., 8.)])
def test_the_whole_strength_reaches_the_video_rows(pair, dtype):
    q, k = torch.randn(2, 1, 3, 18, 32, generator=torch.Generator().manual_seed(5)).to(dtype)
    weak = tuple(x * .24 / max(map(abs, pair)) for x in pair)          # the most a learned amount may be
    counts = []
    for amounts, limit in ((weak, None), (pair, forced.logit_limit(*pair))):
        stats = {"rows": [], "skips": {}}
        out = server.steer(q, k, LAYOUT, *amounts, stats, limit)
        counts.append(sum(row[2][2].item() for row in stats["rows"]))
        assert torch.equal(out[:, :, :10], q[:, :, :10])
    if dtype == torch.float32:
        assert counts[1] == counts[0] > 0        # a stronger push loses no row to the limit
    rows = (out != q).any(-1)
    contrast = (k[:, :, :2].float().mean(2, True) - k[:, :, 6:].float().mean(2, True)) / 32 ** .5
    moved = ((out.float() - q.float()) * contrast).sum(-1)[rows]
    assert torch.allclose(moved, torch.full_like(moved, pair[0]), atol=.2 * abs(pair[0]) + .001)
    # The learned limit alone would refuse part of them.
    assert forced.logit_limit(*pair) > logit_limit(*pair) == 1.
    assert forced.logit_limit(*weak) == logit_limit(*weak)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("amount", [.5, -1., 6.])
def test_the_pull_to_the_sound_moves_the_video_rows_and_nothing_else(amount, dtype):
    q, k = torch.randn(2, 1, 3, 18, 32, generator=torch.Generator().manual_seed(5)).to(dtype)
    before = q.clone()
    out, heads = forced.toward_sound(q, k, LAYOUT, amount)
    assert heads.tolist() == [3, 3] and torch.equal(q, before) and torch.equal(out[:, :, :6], q[:, :, :6]) and out.dtype == dtype
    scores = lambda x: x[:, :, 6:].float() @ k.float().transpose(-1, -2) / 32 ** .5      # noqa: E731
    moved = scores(out) - scores(q)
    text, audio, video = (moved[..., a:b].mean(-1) for a, b, _ in LAYOUT.segments)
    near = dict(atol=.02 * abs(amount) + .02, rtol=0)
    torch.testing.assert_close(audio - video, torch.full_like(audio, amount), **near)
    torch.testing.assert_close(text - video, torch.zeros_like(text), **near)                 # the prompt keeps its say


def test_a_clip_without_sound_and_a_sound_like_the_prompt_are_left_alone():
    q, k = torch.randn(2, 1, 3, 18, 32, generator=torch.Generator().manual_seed(5))
    silent = SimpleNamespace(segments=[(0, 2, "text"), (2, 18, "video")])
    assert forced.toward_sound(q, k, silent, 1.) == (q, None) and forced.toward_sound(q, k, None, 1.) == (q, None)
    k[:, :, 2:6] = k[:, :, :2].mean(2, True)
    out, heads = forced.toward_sound(q, k, LAYOUT, 1.)
    assert heads.tolist() == [0, 3] and torch.equal(out, q)


def test_a_forced_clip_runs_the_push_and_teaches_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(taste, "ROOT", tmp_path)
    net = tiny_h3(blocks=12)
    cond = H3Conditioning(torch.randn(1, 4, 48), torch.ones(4, dtype=torch.long))
    shapes = [torch.Size([1, 8, 3, 8, 12]), torch.Size([1, 6, 2, 5])]

    def generate(settings):
        sent, pending, notes = learning.prepare(manifest(settings))
        job, hooks = Stations({**sent, "plan": [{"module": ID, "station": "sample"}]}, feature_modules()), RunHooks()
        hooks.state.steps = 3
        job.join("sample", None, hooks, model=net, values={})
        out, _ = net.denoise(cond, shapes, 3, schedules.h3_refine(net.sampling, 3),
                             steppers.h3_detail, hooks.stepper(), torch.device("cpu"), wrap=hooks.wrap, state=hooks.state,
                             run_hooks=hooks, note=lambda _: None)
        return out, sent, pending, notes, job

    plain = generate({"enabled": True})
    weak, strong, zero = generate(push(.1, 0.)), generate(push(2., 0.)), generate(push(0., 0.))
    assert torch.isfinite(generate(push(8., 8.))[0]).all()
    assert plain[1]["learned"][ID] and not strong[1]["learned"][ID]
    assert any("nothing is learned" in n for n in strong[3])
    heard = generate(push(0., 0., force_sound=1.))
    report, = [n for n in heard[4].notes if "Steering" in n]
    assert "Steering applied" in report and "sound +1.00" in report and " heads" in report and "query rows" not in report and "edits on" not in report
    assert (heard[0] - zero[0]).norm() > 0 and not heard[4].captures.get(ID)
    report, = [n for n in strong[4].notes if "Steering" in n]
    assert "Steering applied, forced strength, prompt +2.00, previous frame +0.00" in report and "3/3 steps, 0 of 6 edits on the fast kernel, the others on the plain path" in report
    assert any("Steering skipped, forced strength" in n for n in zero[4].notes)
    assert torch.isfinite(strong[0]).all()
    assert (strong[0] - zero[0]).norm() > (weak[0] - zero[0]).norm() > 0
    assert not strong[4].captures.get(ID)
    learning.finish("clip", strong[2], {"captures": strong[4].captures})
    assert taste.rate("clip", "disliked")["recorded"] == []
    assert learning.prepare(manifest({"enabled": True}))[0]["learned"] == plain[1]["learned"]
    assert client.KIND == ID


def test_an_error_leaves_the_clip_running(monkeypatch):
    notes, hooks = [], RunHooks()
    hooks.state.steps, hooks.state.step = 2, 0
    monkeypatch.setattr(server, "steer", None)
    server.sample(SimpleNamespace(hooks=hooks, learned={}, settings=push(1., 0.), note=notes.append))
    q = torch.zeros(1, 1, 18, 8)
    assert hooks.points["attention"][0](lambda q, k, v, info: q, q, q, q, {"block_index": 12, "layout": LAYOUT}) is q
    assert len(notes) == 1 and "error" in notes[0]
