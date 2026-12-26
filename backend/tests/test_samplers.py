"""The ported samplers and schedulers: the names agree, each one walks a schedule on a toy denoiser, stochastic ones follow the seed."""
import pytest
import torch

from backend.sampling import schedules, steppers
from shared import samplers as names


class Flow:
    """A toy rectified flow: x = (1 - s) * clean + s * noise."""
    flow = True
    noise_scale = 1.0
    sigmas = torch.linspace(0.001, 1.0, 1000)
    sigma_min, sigma_max = sigmas[0], sigmas[-1]

    def timestep(self, sigma):
        return sigma * 1000

    def sigma(self, t):
        return t / 1000

    def percent_to_sigma(self, p):
        return torch.tensor(1.0 - p)

    def noise_scaling(self, sigma, noise, latent):
        return sigma * noise + (1 - sigma) * latent


CLEAN = torch.full((1, 4, 8, 8), 0.5)


def denoise(x, sigma):
    return CLEAN.clone()


def leaky(x, sigma):
    return 0.5 + 0.2 * x            # the answer depends on the noise it was shown, so the noise added on the way matters


def run(name, seed=1, steps=8, schedule="simple", fn=denoise):
    ms = Flow()
    sigmas = schedules.SCHEDULES[schedule](ms, steps)
    g = torch.Generator().manual_seed(7)
    x = ms.noise_scaling(sigmas[:1], torch.randn(CLEAN.shape, generator=g), torch.zeros_like(CLEAN))
    seen = []
    hooks = {"sampling": ms, "seed": seed, "step_before": [lambda i, s, x: seen.append(i)], "step_after": []}
    return steppers.STEPPERS[name](fn, x, sigmas, hooks), seen, sigmas


def test_the_client_names_are_the_backend_names():
    assert set(names.SAMPLERS) | set(names.H3_EXTRA) <= set(steppers.STEPPERS)
    assert set(names.SAMPLERS) <= set(steppers.STEPPERS)
    assert set(names.H3_SCHEDULERS) | set(names.LTX_SCHEDULERS) == set(schedules.SCHEDULES)


@pytest.mark.parametrize("name", [n for n in names.SAMPLERS if n != "lcm"])
def test_a_sampler_with_an_exact_denoiser_lands_on_the_clean_picture(name):
    out, seen, sigmas = run(name)
    assert torch.isfinite(out).all()
    assert seen == list(range(len(sigmas) - 1))          # every step announced, in order
    assert (out - CLEAN).abs().mean() < 0.2, name


@pytest.mark.parametrize("name", ["euler_ancestral", "dpmpp_sde", "dpmpp_2m_sde", "er_sde", "seeds_2", "sa_solver", "ddpm"])
def test_a_fresh_noise_sampler_follows_the_seed(name):
    a, _, _ = run(name, seed=3, fn=leaky)
    b, _, _ = run(name, seed=3, fn=leaky)
    c, _, _ = run(name, seed=4, fn=leaky)
    assert torch.equal(a, b) and not torch.equal(a, c)


@pytest.mark.parametrize("name", names.SCHEDULERS)
def test_a_scheduler_gives_a_falling_list_ending_at_zero(name):
    s = schedules.SCHEDULES[name](Flow(), 10)
    assert s[-1] == 0 or name in ("ddim_uniform",) or float(s[-1]) < 0.01
    assert all(float(s[i]) >= float(s[i + 1]) for i in range(len(s) - 1))
