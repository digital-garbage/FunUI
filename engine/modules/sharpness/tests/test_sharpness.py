"""Sharpness, with the same cases as v5's tests."""

import pytest

torch = pytest.importorskip("torch")

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from engine.models.h3 import sampling as S
from engine.modules.sharpness import server


def install(**values):
    hooks = RunHooks()
    run = ModuleRun("sharpness", {"enabled": True, **values}, hooks, None)
    server.sample(run)
    return hooks, run


def calls(hooks, answers, steps=4):
    hooks.state.steps = steps
    out = []
    for i, a in enumerate(answers):
        hooks.state.step = i
        out.append(hooks.wrap("model_call", lambda x, s, a=a: a)(a, torch.tensor(1.0)))
    return out


def test_a_plain_latent_is_pushed_away_from_the_previous_prediction_in_the_last_part_only():
    hooks, run = install(amount=0.5, last_part=0.5)
    x = torch.randn(1, 4, 3, 8, 8)
    outs = [x * f for f in (0.9, 0.5, 0.2, 0.1)]
    got = calls(hooks, outs)
    assert torch.equal(got[0], outs[0]) and torch.equal(got[1], outs[1])
    for i in (2, 3):
        assert torch.allclose(got[i], outs[i] + 0.25 * (outs[i] - got[i - 1]), atol=1e-5)
    assert "amount 0.5" in run.notes[0]


def test_a_packed_answer_is_edited_on_the_picture_only_and_the_last_step_too():
    hooks, _ = install(amount=1.0, last_part=1.0)
    v, a = torch.randn(1, 4, 3, 8, 8), torch.randn(1, 8, 5)
    x0, shapes = S.pack_latents([v, a])
    hooks.state.video_of = lambda p: (lambda parts: (parts[0], lambda nv: S.pack_latents([nv, *parts[1:]])[0]))(S.unpack_latents(p, shapes))
    answers = [x0 * f for f in (0.9, 0.5, 0.2, 0.1)]
    got = calls(hooks, answers)
    assert torch.equal(got[0], answers[0])
    for i in (1, 3):
        g, w = S.unpack_latents(got[i], shapes), S.unpack_latents(answers[i], shapes)
        assert not torch.allclose(g[0], w[0]) and torch.equal(g[1], w[1])


def test_a_new_size_is_never_compared_with_the_smaller_one_before_it():
    hooks, _ = install(amount=1.0, last_part=1.0)
    small, big = torch.randn(1, 4, 3, 4, 4), torch.randn(1, 4, 3, 8, 8)
    got = calls(hooks, [small, small * 0.5, big, big * 0.5])
    assert torch.equal(got[0], small) and not torch.equal(got[1], small * 0.5)
    assert torch.equal(got[2], big) and not torch.equal(got[3], big * 0.5)


def test_amount_zero_adds_no_hook():
    hooks, run = install(amount=0.0)
    assert not hooks.has("model_call") and run.notes == ["amount 0: nothing to do"]
