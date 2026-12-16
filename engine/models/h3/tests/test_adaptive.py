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


def test_velocity_correction_improves_smooth_flow_and_does_not_extrapolate_audio():
    # With descending noise the velocity is 1 + (1-sigma)/4. Its integral is 1.125.
    def clean(x, sigma):
        return x + sigma * (1 + (1 - sigma) / 4)
    sigmas = schedules.h3_balanced(ModelSamplingAV(), 8)
    start = torch.zeros(1, 1, 8)
    split = lambda x: (x[..., :5], lambda v: torch.cat([v, x[..., 5:]], -1))
    result = steppers.h3_adaptive(clean, start, sigmas, {"video_of": split})
    baseline = steppers.euler(clean, start, sigmas)
    assert torch.allclose(result[..., 5:], baseline[..., 5:])
    assert (result[..., :5] - 1.125).abs().max() < (baseline - 1.125).abs().max()


def test_reversing_velocity_and_reversing_slope_back_off_to_euler():
    from backend.sampling.h3_adaptive import _predict
    v = torch.ones(1, 1, 4)
    ratio = torch.tensor(1.)
    for prev, change in [(-v, None), (0.9*v, -0.1*v)]:
        prediction, _ = _predict(v, prev, change, ratio, ratio)
        assert torch.allclose(prediction, v)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_partial_stage_keeps_residual_noise_and_honours_step_edits(dtype):
    x = torch.ones(1, 1, 6, dtype=dtype)
    sigmas = torch.tensor([1., .75, .5])
    result = steppers.h3_adaptive(lambda x, s: torch.zeros_like(x), x, sigmas,
                                  {"step_before": [lambda i, s, x: x*2 if i == 0 else None]})
    assert result.dtype == dtype and torch.equal(x, result)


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
            if i in (0, small - 1, small, small + full - 1):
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


def test_local_edge_reversal_is_protected_even_in_a_large_steady_field():
    from backend.sampling.h3_adaptive import _predict
    previous = torch.ones(1, 1, 2048)
    v = previous.clone()
    v[..., :3] = torch.tensor([-0.5, 0., 0.1])
    predicted, _ = _predict(v, previous, None, torch.tensor(2.), None)
    assert torch.equal(predicted[..., :2], v[..., :2])
    assert 0.09 - 1e-6 <= predicted[..., 2].item() < 0.1
