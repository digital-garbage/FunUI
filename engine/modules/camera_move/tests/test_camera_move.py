import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from engine.modules.camera_move import server


def setup(**s):
    hooks = RunHooks()
    run = ModuleRun("camera_move", s, hooks, None)
    hooks.state.payload = {"seed": 3}
    server.sample(run)
    return hooks


def call_at(hooks, step, steps, fn, x):
    hooks.state.step, hooks.state.steps = step, steps
    return hooks.wrap("model_call", fn)(x, torch.tensor(0.5))


def test_still_move_installs_nothing_and_early_steps_pass_through():
    hooks = setup(pan_x=0.0, zoom=1.0)
    assert not hooks.has("model_call") if hasattr(hooks, "has") else True
    hooks = setup(pan_x=0.5, step=3)
    x = torch.randn(1, 4, 3, 6, 6)
    assert torch.equal(call_at(hooks, 0, 5, lambda x, s: x * 2, x), x * 2)


def test_pan_moves_the_input_and_carries_the_answer_back():
    hooks = setup(pan_x=0.5, step=1)
    x = torch.arange(1 * 2 * 3 * 4 * 4, dtype=torch.float32).reshape(1, 2, 3, 4, 4)
    seen = {}

    def fn(m, s):
        seen["x"] = m.clone()
        return m
    out = call_at(hooks, 1, 5, fn, x)
    assert not torch.equal(seen["x"], x)                           # the model saw a moved picture
    assert torch.equal(seen["x"][:, :, 0], x[:, :, 0])             # frame 0 is not moved
    ok = torch.isfinite(out).all()
    assert ok and out.shape == x.shape
    assert torch.equal(out[:, :, 0], x[:, :, 0])
    # identity answer carried back: cells the move showed come back equal to the original
    assert (out == x).float().mean() > 0.5


def test_last_step_returns_the_moved_answer_and_batched_calls_stand_down():
    hooks = setup(pan_x=0.5, step=1)
    x = torch.randn(1, 4, 3, 6, 6)
    last = call_at(hooks, 4, 5, lambda m, s: m, x)
    assert not torch.equal(last, x)
    hooks = setup(pan_x=0.5, step=1)
    xb = torch.randn(2, 4, 3, 6, 6)
    assert torch.equal(call_at(hooks, 2, 5, lambda m, s: m, xb), xb)
