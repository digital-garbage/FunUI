import math

import pytest
import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import steppers
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.noise_merge import server


def test_mixed_noise_keeps_unit_variance_and_merge_keeps_the_base_spread():
    a, b = torch.randn(1, 8, 4, 16, 16), torch.randn(1, 8, 4, 16, 16)
    assert abs(float(server.mix_noise(a, b, 0.5).std()) - 1.0) < 0.05
    base, other = a * 2, b * 0.5
    merged = server.merge(base, other, 0.5)
    assert abs(float(merged.std()) - float(base.std())) < 1e-3
    assert torch.equal(server.second_input(a, b, 1e-5, 1, 0, 1.0), a)


def generate(settings, steps=4):
    model = tiny_h3(blocks=3)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])]
    hooks, calls = RunHooks(), []
    values = {}
    run = ModuleRun("noise_merge", settings, hooks, None, model=model, values=values)
    server.sample(run)
    hooks.add("model_call", lambda call, x, s, *r: (calls.append(1), call(x, s, *r))[1])
    hooks.state.steps = steps
    out = model.denoise(cond, shapes, 3, torch.linspace(1.0, 0.0, steps + 1), steppers.STEPPERS["euler"], hooks.stepper(), torch.device("cpu"),
                        wrap=hooks.wrap, state=hooks.state, run_hooks=hooks, noise_edit=values.get("noise_edit"))
    return out[0], run, len(calls)


def test_answers_cost_one_extra_pass_per_named_step_and_change_the_picture():
    plain, _, base_calls = generate({"what": "answers", "steps": "9", "strength": 0.5})              # step 9 never comes: nothing merged
    merged, run, calls = generate({"what": "answers", "steps": "2-3", "strength": 0.5, "seed": 5})
    assert calls == base_calls + 2 and not torch.allclose(plain, merged) and any("step 2" in n for n in run.notes)
    kept, _, calls0 = generate({"what": "answers", "steps": "2", "strength": 0.0})
    assert torch.allclose(plain, kept) and calls0 == base_calls


def test_second_run_goes_on_every_step_to_the_last_named_and_noise_mode_is_free():
    _, _, base_calls = generate({"what": "answers", "steps": "9"})
    _, run, calls = generate({"what": "parallel", "steps": "3", "strength": 0.5, "seed": 5})
    assert calls == base_calls + 3
    plain, _, _ = generate({"what": "answers", "steps": "9"})
    mixed, run, calls = generate({"what": "noise", "strength": 0.5, "seed": 5})
    assert calls == base_calls and not torch.allclose(plain, mixed) and "second seed's (5)" in run.notes[0]


def test_strength_zero_keeps_the_main_prompt_even_with_options():
    import torch
    from backend.hooks import RunHooks
    from backend.modules import ModuleRun
    options = [torch.randn(1, 4, 48), torch.randn(1, 4, 48)]
    hooks = RunHooks()
    run = ModuleRun("noise_merge", {"what": "answers", "steps": "1-4", "strength": 0.0, "seed": 3}, hooks, None, values={"options": lambda: options})
    server.sample(run)
    hooks.state.step, hooks.state.steps = 1, 4
    x = torch.randn(1, 4, 2, 3, 3)
    seen = []
    out = hooks.wrap("model_call", lambda x, s: (seen.append(hooks.state.pinned), x)[1])(x, torch.tensor(0.5))
    assert seen == [False] and torch.equal(out, x)
