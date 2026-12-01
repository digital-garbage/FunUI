import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from engine.modules.momentum import server


def run_steps(strength, answers, below=1.0, decay=0.5):
    hooks = RunHooks()
    server.sample(ModuleRun("momentum", {"strength": strength, "below_sigma": below, "decay": decay}, hooks, None))
    hooks.state.steps = len(answers)
    x = torch.ones(1, 4, 2, 4, 4)
    got = []
    for i, a in enumerate(answers):
        hooks.state.step = i
        got.append(hooks.wrap("model_call", lambda x, s, a=a: a)(x, torch.tensor(0.5)))
    return x, got


def test_strength_zero_and_the_last_step_are_untouched():
    answers = [torch.randn(1, 4, 2, 4, 4) for _ in range(4)]
    _, got = run_steps(0.0, answers)
    assert all(torch.equal(g, a) for g, a in zip(got, answers))
    _, got = run_steps(1.0, answers)
    assert torch.equal(got[-1], answers[-1]) and torch.allclose(got[0], answers[0], atol=1e-6)    # the first has no history yet
    assert not torch.equal(got[1], answers[1])


def test_full_strength_follows_the_average_direction():
    a, b = torch.zeros(1, 4, 2, 4, 4), torch.full((1, 4, 2, 4, 4), 0.5)
    x, got = run_steps(1.0, [a, b, a], decay=0.5)
    d0, d1 = (x - a) / 0.5, (x - b) / 0.5
    want = x - 0.5 * (0.5 * d0 + 0.5 * d1)
    assert torch.allclose(got[1], want, atol=1e-6)


def test_blend_stays_off_above_the_start_level():
    answers = [torch.randn(1, 4, 2, 4, 4) for _ in range(3)]
    _, got = run_steps(1.0, answers, below=0.4)          # sigma 0.5 is not below 0.4
    assert all(torch.equal(g, a) for g, a in zip(got, answers))
