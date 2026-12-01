import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import steppers
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.turbo_sampler import server


def generate(settings, steps=4, base="euler"):
    model = tiny_h3(blocks=2)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])]
    hooks, values, calls = RunHooks(), {}, []
    if settings is not None:
        server.sample(ModuleRun("turbo_sampler", settings, hooks, None, model=model, values=values))
    hooks.add("model_call", lambda call, x, s, *r: (calls.append(hooks.state.probing), call(x, s, *r))[1])
    hooks.state.steps = steps
    out = model.denoise(cond, shapes, 3, torch.linspace(1.0, 0.0, steps + 1), steppers.STEPPERS[base], hooks.stepper(),
                        torch.device("cpu"), wrap=hooks.wrap, state=hooks.state, run_hooks=hooks, stepper_wrap=values.get("stepper_wrap"))
    return out, calls


def test_no_noise_no_polish_is_plain_euler():
    plain, _ = generate(None)
    turbo, calls = generate({"noise_start": 0.0, "noise_end": 0.0, "second_order": 0.0, "polish": 0.0})
    assert torch.allclose(plain[0], turbo[0], atol=1e-5) and torch.allclose(plain[1], turbo[1], atol=1e-5)
    assert len(calls) == 4


def test_fresh_noise_changes_the_picture_and_polish_costs_one_probed_call():
    plain, _ = generate(None)
    noisy, calls = generate({"noise_start": 0.5, "noise_end": 0.0, "second_order": 0.0, "polish": 0.25})
    assert not torch.allclose(plain[0], noisy[0]) and torch.isfinite(noisy[0]).all()
    assert calls == [False] * 4 + [True]
    again, _ = generate({"noise_start": 0.5, "noise_end": 0.0, "second_order": 0.0, "polish": 0.25})
    assert torch.equal(noisy[0], again[0])               # fixed by the seed


def test_second_order_and_keep_sampler_run():
    out, calls = generate({"noise_start": 0.0, "noise_end": 0.0, "second_order": 0.5, "polish": 0.0}, steps=5)
    plain, _ = generate(None, steps=5)
    assert not torch.allclose(out[0], plain[0]) and torch.isfinite(out[0]).all()
    kept, calls = generate({"keep_sampler": True, "noise_start": 0.4, "noise_end": 0.0, "polish": 0.2}, base="dpmpp_2m")
    assert torch.isfinite(kept[0]).all() and calls[-1] is True
