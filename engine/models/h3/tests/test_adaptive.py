"""Short H3 runs, including the packed sound, both sides of the resize and both precision modes."""

import pytest
import torch

from backend.hooks import RunHooks
from backend.sampling import schedules, steppers
from engine.models.h3.sampling import ModelSamplingAV, time_snr_shift, time_shift_sigma
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.two_stage.server import Stages


@pytest.mark.parametrize("n", [1, 2, 5, 8, 200])
@pytest.mark.parametrize("shifts", [(12, 3), (1, 1), (5, 9)])
def test_balanced_inverts_both_stream_clocks(n, shifts):
    ms = ModelSamplingAV(*shifts)
    s = schedules.h3_balanced(ms, n)
    assert len(s) == n + 1 and s[0] == 1 and s[-1] == 0 and (s[:-1] > s[1:]).all()
    t = time_shift_sigma(s, ms.shift, 1.)
    audio = time_snr_shift(ms.audio_shift, t)
    assert torch.allclose((2*t + s + audio) / 4, torch.linspace(1., 0., n+1), atol=1e-6)


def test_beta57_uses_res4lyf_parameters():
    ms = ModelSamplingAV()
    assert torch.equal(schedules.beta57(ms, 8), schedules.beta(ms, 8, 0.5, 0.7))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_consistency_on_both_streams_with_independent_stage_noise(dtype):
    ms = ModelSamplingAV()
    start = torch.ones(1, 1, 64, dtype=dtype)
    sigmas = torch.tensor([1., .75, .5])
    hooks = {"sampling": ms, "seed": 42, "step_before": [lambda i, s, x: x*2 if i == 0 else None]}
    def clean(x, sigma):
        return x * .3
    reference = steppers.consistency(clean, start, sigmas, hooks)
    first = steppers.h3_adaptive(clean, start, sigmas, hooks)
    assert first.dtype == dtype and torch.equal(first, reference)
    second = {**hooks, "stage": (5, 8, True)}
    full = steppers.h3_adaptive(clean, start, sigmas, second)
    assert torch.equal(full, steppers.h3_adaptive(clean, start, sigmas, second))
    assert not torch.equal(full, first)
    assert second["seed"] == 42
    # Terminal prediction is returned without noise on either stream.
    terminal = steppers.h3_adaptive(clean, start, torch.tensor([.5, 0.]), second)
    assert torch.equal(terminal, clean(start * 2, .5))


@pytest.mark.parametrize("small,full", [(5, 3), (3, 2)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_native_two_stage_sampling_has_one_evaluation_per_step_and_resets_history(small, full, dtype):
    model = tiny_h3(blocks=2)
    model.denoiser.to(dtype)
    model.denoiser.dtype = dtype
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)).to(dtype), torch.ones(4, dtype=torch.long))
    shapes = [torch.Size([1, 8, 3, 8, 12]), torch.Size([1, 6, 2, 5])]
    stages = Stages({"steps": small, "refine_steps": full, "size": .5}, lambda _: None)
    stages.values["base_schedule"] = "h3_balanced"
    # Deliberately different main step count. The two-stage grid must use the actual budget.
    base = schedules.h3_balanced(model.sampling, 20)

    def run():
        hooks = RunHooks()
        calls, steps, raw = [], [], []
        def observe(call, x, sigma):
            calls.append(float(sigma[0]))
            raw.append(call(x, sigma))
            return raw[-1]
        def after(i, x, clean):
            steps.append(i)
            assert torch.equal(clean, raw[-1])
        hooks.add("model_call", observe)
        hooks.add("step_after", after)
        out = model.denoise(cond, shapes, 3, base, steppers.STEPPERS["h3_adaptive"], hooks.stepper(), torch.device("cpu"),
                            wrap=hooks.wrap, state=hooks.state, run_hooks=hooks, stages=stages, note=lambda _: None)
        assert len(calls) == small + full and steps == list(range(small + full))
        assert torch.allclose(torch.tensor(calls[:small]), schedules.h3_balanced(model.sampling, small + full)[:small])
        assert torch.allclose(torch.tensor(calls[small:]), schedules.h3_balanced(model.sampling, full, calls[small])[:-1])
        for stream, shape in zip(out, shapes):
            assert stream.shape == shape and torch.isfinite(stream).all()
        return out

    assert all(torch.equal(a, b) for a, b in zip(run(), run()))
