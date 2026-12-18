"""Schedules, steppers and guidance without a model."""

import pytest

torch = pytest.importorskip("torch")

from backend.sampling import guidance, schedules, steppers  # noqa: E402
from backend.sampling.discrete import DiscreteEps  # noqa: E402


def test_schedules_known_values():
    ms = DiscreteEps()
    n = schedules.normal(ms, 8)
    assert len(n) == 9 and float(n[-1]) == 0.0
    assert abs(float(n[0]) - 14.6146) < 1e-3 and abs(float(n[1]) - 6.6780) < 1e-3
    k = schedules.karras(ms, 8)
    assert len(k) == 9 and float(k[-1]) == 0.0 and abs(float(k[0]) - 14.6146) < 1e-3


@pytest.mark.parametrize("name", sorted(set(steppers.STEPPERS) - {"consistency", "h3_adaptive", "h3_detail"}))
def test_perfect_denoiser_lands_on_target(name):
    target = torch.full((1, 4, 8, 8), 0.5)
    sigmas = schedules.karras(DiscreteEps(), 6)
    x = torch.randn(1, 4, 8, 8) * sigmas[0] + target
    out = steppers.STEPPERS[name](lambda x, s: target.clone(), x, sigmas)
    assert torch.allclose(out, target, atol=1e-5)


@pytest.mark.parametrize("name", sorted(set(steppers.STEPPERS) - {"consistency", "h3_adaptive", "h3_detail"}))
def test_step_hooks_called_once_per_step(name):
    seen = {"before": 0, "after": 0}
    hooks = {"step_before": [lambda i, s, x: seen.__setitem__("before", seen["before"] + 1)],
             "step_after": [lambda i, x, d: seen.__setitem__("after", seen["after"] + 1)]}
    sigmas = schedules.karras(DiscreteEps(), 5)
    steppers.STEPPERS[name](lambda x, s: x * 0, torch.randn(1, 4, 4, 4), sigmas, hooks)
    assert seen == {"before": 5, "after": 5}


@pytest.mark.parametrize("together", [True, False])
def test_cfg_mixes_and_orders(together):
    calls = []

    def model(x, s, ctx):
        calls.append(ctx.shape[0])
        return ctx[:, :1, :1].reshape(-1, 1, 1, 1).expand_as(x).clone()

    cond, uncond = torch.full((1, 77, 4), 2.0), torch.full((1, 77, 4), 1.0)
    out = guidance.cfg(model, cond, uncond, 3.0, together=together)(torch.zeros(1, 4, 2, 2), torch.ones(1))
    assert torch.allclose(out, torch.full_like(out, 1.0 + (2.0 - 1.0) * 3.0))
    assert calls == ([2] if together else [1, 1])


def test_cfg_scale_one_skips_uncond():
    calls = []
    model = lambda x, s, c: (calls.append(1), x)[1]
    guidance.cfg(model, torch.zeros(1, 77, 4), torch.zeros(1, 77, 4), 1.0)(torch.zeros(1, 4, 2, 2), torch.ones(1))
    assert len(calls) == 1


class FlowScaling:
    def noise_scaling(self, sigma, noise, latent):
        sigma = sigma.reshape(-1, *([1] * (noise.dim() - 1)))
        return sigma * noise + (1.0 - sigma) * latent


def test_the_consistency_sampler_lands_on_the_guess_follows_x_and_needs_the_models_scaling():
    target = torch.full((1, 4, 8, 8), 0.5, dtype=torch.float64)
    sigmas = torch.tensor([1.0, 0.9, 0.5, 0.0])
    seen = []
    hooks = {"sampling": FlowScaling(), "seed": 3, "step_after": [lambda i, x, d: seen.append(i)]}
    x = torch.randn(1, 4, 8, 8, dtype=torch.float64)
    out = steppers.STEPPERS["consistency"](lambda x, s: target.clone(), x, sigmas, hooks)
    assert torch.allclose(out, target) and out.dtype == torch.float64 and seen == [0, 1, 2]
    with pytest.raises(ValueError, match="noise scaling"):
        steppers.STEPPERS["consistency"](lambda x, s: target.clone(), x, sigmas)
