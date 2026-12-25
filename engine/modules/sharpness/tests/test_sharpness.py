"""Sharpness."""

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


def edge(strength, size=8):
    x = torch.ones(1, 4, 2, size, size)
    x[:, :, 0, :, :size // 2] -= strength
    x[:, :, 0, :, size // 2:] += strength
    return x


def test_advanced_boosts_a_growing_edge_only_in_its_frame_and_window():
    hooks, _ = install(method="advanced", amount=1, last_part=0.35)
    answers = [edge(v) for v in (0, 0.04, 0.08, 0.12)]
    got = calls(hooks, answers)
    assert all(torch.equal(got[i], answers[i]) for i in (0, 1))
    for i in (2, 3):
        assert (got[i][:, :, 0, :, 4] > answers[i][:, :, 0, :, 4]).all()
        assert (got[i][:, :, 0, :, 3] < answers[i][:, :, 0, :, 3]).all()
        assert torch.equal(got[i][:, :, 1], answers[i][:, :, 1])
        assert torch.equal(got[i][..., :3], answers[i][..., :3])
    # History uses the model's predictions, not our previous boost.
    assert torch.allclose(got[2] - answers[2], got[3] - answers[3], atol=1e-6)


@pytest.mark.parametrize("strengths", [(0.24, 0.20, 0.16, 0.12), (0, 0.1, 0.04, 0.12), (0.1,) * 4])
def test_advanced_leaves_fading_reversing_and_static_detail_alone(strengths):
    hooks, _ = install(method="advanced", amount=1, last_part=0.25)
    answers = [edge(v) + i * 0.25 for i, v in enumerate(strengths)]
    assert torch.allclose(calls(hooks, answers)[-1], answers[-1], atol=1e-6)


def test_advanced_two_step_limit_audio_and_resolution_reset():
    hooks, _ = install(method="advanced", amount=1, last_part=0.05)
    v, a = edge(0.9), torch.randn(1, 8, 5)
    packed, shapes = S.pack_latents([v, a])
    hooks.state.video_of = lambda p: (lambda parts: (parts[0], lambda nv: S.pack_latents([nv, *parts[1:]])[0]))(S.unpack_latents(p, shapes))
    before = S.pack_latents([edge(0), a])[0]
    out = calls(hooks, [before, packed], steps=2)[1]
    video, sound = S.unpack_latents(out, shapes)
    assert torch.equal(sound, a) and not torch.equal(video, v)
    assert ((video - v).norm(dim=1) <= 0.05 * v.norm(dim=1) + 1e-6).all()
    hooks, _ = install(method="advanced", amount=1, last_part=1)
    answers = [edge(0.1, 4), edge(0.2, 4), edge(0.3), edge(0.4)]
    out = calls(hooks, answers)
    assert torch.equal(out[2], answers[2]) and not torch.equal(out[3], answers[3])


def test_advanced_does_not_learn_from_probes_or_second_calls_in_one_step():
    hooks, _ = install(method="advanced", amount=1, last_part=1)
    hooks.state.steps = 3
    fn = hooks.wrap("model_call", lambda x, s: x)
    for i in range(3):
        hooks.state.step = i
        hooks.state.probing = True
        probe = edge(0.9)
        assert fn(probe, None) is probe
        hooks.state.probing = False
        got = fn(edge(i * 0.1), None)
        assert fn(probe, None) is probe
    assert (got[:, :, 0, :, 4] > 1.2).all()


def test_classic_is_the_same_after_trial_passes():
    got = []
    for probes in (0, 2):
        hooks, _ = install(amount=1, last_part=1)
        hooks.state.steps = 2
        fn = hooks.wrap("model_call", lambda x, s: x)
        hooks.state.probing = True
        for i in range(probes):
            hooks.state.step = i
            fn(edge(0.9), None)
        hooks.state.probing = False
        hooks.state.step = 0
        got.append(fn(edge(0.2), None))
    assert torch.equal(got[0], got[1])


def test_classic_acts_on_the_last_step_of_a_run_of_few_steps():
    for steps in (2, 3):
        hooks, _ = install(amount=1, last_part=0.05)
        answers = [edge(0.1 * (i + 1)) for i in range(steps)]
        got = calls(hooks, answers, steps=steps)
        assert all(torch.equal(g, a) for g, a in zip(got[:-1], answers)) and not torch.equal(got[-1], answers[-1])


def test_the_log_says_when_nothing_was_sharpened_and_when_it_cannot_show():
    small, big = torch.randn(1, 4, 3, 4, 4), torch.randn(1, 4, 3, 8, 8)
    hooks, run = install(amount=1.0, last_part=0.3)
    for _ in range(2):                                  # two chunks: said once
        calls(hooks, [small, small * 0.5, small * 0.2, big])
    assert sum("nothing was sharpened" in n for n in run.notes) == 1
    hooks, run = install(amount=1.0, last_part=0.3)
    calls(hooks, [big, big * 0.5, big * 0.2, big * 0.1])
    assert len(run.notes) == 1
    hooks, run = install(amount=1.0, last_part=0.3)
    hooks.state.dwd = True
    calls(hooks, [big, big * 0.5, big * 0.2, big * 0.1])
    assert any("does not show" in n for n in run.notes)
