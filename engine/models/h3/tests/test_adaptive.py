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
@pytest.mark.parametrize("sampler,schedule", [("h3_adaptive", "h3_balanced"), ("h3_detail", "h3_refine")])
def test_native_two_stage_sampling_has_one_evaluation_per_step_and_resets_history(small, full, dtype, sampler, schedule):
    model = tiny_h3(blocks=2)
    model.denoiser.to(dtype)
    model.denoiser.dtype = dtype
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)).to(dtype), torch.ones(4, dtype=torch.long))
    shapes = [torch.Size([1, 8, 3, 8, 12]), torch.Size([1, 6, 2, 5])]
    stages = Stages({"steps": small, "refine_steps": full, "size": .5}, lambda _: None)
    stages.values["base_schedule"] = schedule
    grid = schedules.SCHEDULES[schedule]
    # Deliberately different main step count. The two-stage grid must use the actual budget.
    base = grid(model.sampling, 20)

    def run():
        hooks = RunHooks()
        calls, steps, raw = [], [], []
        def observe(call, x, sigma):
            calls.append(float(sigma[0]))
            raw.append(call(x, sigma))
            return raw[-1]
        def after(i, x, clean):
            steps.append(i)
            if sampler == "h3_adaptive" or i <= small:
                assert torch.equal(clean, raw[-1])
        hooks.add("model_call", observe)
        hooks.add("step_after", after)
        out = model.denoise(cond, shapes, 3, base, steppers.STEPPERS[sampler], hooks.stepper(), torch.device("cpu"),
                            wrap=hooks.wrap, state=hooks.state, run_hooks=hooks, stages=stages, note=lambda _: None)
        assert len(calls) == small + full and steps == list(range(small + full))
        assert torch.allclose(torch.tensor(calls[:small]), grid(model.sampling, small + full)[:small])
        if schedule == "h3_balanced":
            assert torch.allclose(torch.tensor(calls[small:]), schedules.h3_balanced(model.sampling, full, calls[small])[:-1])
        else:
            assert torch.allclose(torch.tensor(calls[small+1:]), grid(model.sampling, small + full)[small+1:-1])
        for stream, shape in zip(out, shapes):
            assert stream.shape == shape and torch.isfinite(stream).all()
        return out

    assert all(torch.equal(a, b) for a, b in zip(run(), run()))


@pytest.mark.parametrize("small,full", [(3, 2), (5, 3)])
def test_detail_only_refines_stable_video_on_full_grid(small, full):
    from engine.models.h3.sampling import pack_latents, unpack_latents
    ms = ModelSamplingAV()
    st = Stages({"steps": small, "refine_steps": full}, lambda _: None)
    st.values["base_schedule"] = "h3_refine"
    plan = st.plan(schedules.h3_refine(ms, 20), 40, 40, ms)
    base = schedules.linear_quadratic(ms, small + full)
    assert torch.equal(plan["first"], base[:small+1])
    assert 0 < plan["second"][-2] < base[-2]
    video = torch.zeros(1, 2, 3, 5, 7)
    video[..., 3] = 0.25  # soft transition with room to refine
    video[..., 4:] = 1
    start, shapes = pack_latents([video, torch.ones(1, 3, 2, 4)])
    def split(x):
        v, a = unpack_latents(x, shapes)
        return v, lambda y: pack_latents([y, a])[0]
    def run(fn, stage, grid):
        calls = []
        def predict(x, sigma):
            calls.append(x.clone())
            return start.clone()
        out = fn(predict, start, grid, {"sampling": ms, "stage": stage, "video_of": split})
        assert len(calls) == len(grid)-1
        return [unpack_latents(x, shapes) for x in calls + [out]]
    for offset, grid in [(0, plan["first"]), (small, plan["second"])]:
        stage = (offset, small+full, bool(offset))
        ref = run(steppers.h3_adaptive, stage, grid)
        got = run(steppers.h3_detail, stage, grid)
        for (_, a), (_, b) in zip(ref, got):
            assert torch.equal(a, b)
        if offset:
            assert not torch.equal(ref[-1][0], got[-1][0])
            assert torch.equal(got[-1][0][..., :2], video[..., :2])
        else:
            assert all(torch.equal(a, b) for (a, _), (b, _) in zip(ref, got))


def test_detail_rejects_unstable_edges():
    from backend.sampling.h3_detail import Detail
    detail = Detail(lambda v: (v, lambda y: y))
    x = torch.randn(1, 2, 3, 5, 7)
    detail.predict(x)
    detail.refresh(x)
    assert torch.equal(detail.predict(-x), -x)
    assert torch.equal(detail.refresh(-x), -x)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_detail_preserves_flat_ramps_spots_and_hard_edges(dtype):
    from backend.sampling.h3_detail import Detail
    x = torch.zeros(1, 1, 5, 9, 9, dtype=dtype)
    x[:, :, 1, 4, 4] = 1
    x[:, :, 2, 4, 4] = -1
    x[:, :, 3, :, 4:] = 1
    x[:, :, 4] = torch.arange(9) / 8
    d = Detail(lambda v: (v, lambda y: y))
    d.predict(x)
    d.refresh(torch.ones_like(x))
    assert torch.equal(d.predict(x), x)
    assert torch.equal(d.refresh(torch.zeros_like(x)), torch.zeros_like(x))


@pytest.mark.parametrize("axis", [-1, -2])
def test_detail_recovers_displaced_edges_without_trails_or_noise_reuse(axis):
    from backend.sampling.h3_detail import Detail
    x = torch.zeros(1, 2, 4, 9, 13)
    for frame in range(4):
        x[:, :, frame, :, 4+frame] = .25
        x[:, :, frame, :, 5+frame:] = 1
    if axis == -2:
        x = x.transpose(-1, -2)
    old = x.roll(1, axis)
    d = Detail(lambda v: (v, lambda y: y))
    d.predict(old)
    out = d.predict(x)
    transition = x == .25
    assert torch.all(out[transition] < x[transition])
    assert torch.equal(out[~transition], x[~transition])
    # Single-frame runs exercise the original same-position rule.
    for t in range(x.shape[2]):
        ref = Detail(lambda v: (v, lambda y: y))
        ref.predict(old[:, :, t:t+1])
        baseline = ref.predict(x[:, :, t:t+1])
        assert torch.equal(d.weight[:, :, t:t+1], ref.weight)
        assert (out[:, :, t:t+1] - baseline).abs().max() > .003
    # Identical frames with a shifted prediction alone do not imply motion.
    frozen = x[:, :, :1].expand_as(x)
    d.predict(frozen.roll(1, axis))
    ref = Detail(lambda v: (v, lambda y: y))
    ref.predict(frozen[:, :, :1].roll(1, axis))
    expected = ref.predict(frozen[:, :, :1]).expand_as(frozen)
    assert torch.equal(d.predict(frozen), expected)
