"""Checkpoint 1: the native SD 1.5 path against ComfyUI 0.46.4 golden outputs (CPU, float32).

Needs the SD 1.5 checkpoint and the golden file; skipped when they are not there.
Set FUNUI_SD15 and FUNUI_SD15_GOLDEN to their paths.
"""

import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

CKPT = Path(os.environ.get("FUNUI_SD15", "/home/user/v6env/models/sd15.safetensors"))
GOLDEN = Path(os.environ.get("FUNUI_SD15_GOLDEN", "/home/user/v6env/sd15_golden.safetensors"))
pytestmark = pytest.mark.skipif(not (CKPT.exists() and GOLDEN.exists()), reason="SD 1.5 checkpoint or golden missing")

# ComfyUI drifts this far from itself over a full run when only its attention backend changes
# (max abs on the final latent): euler 0.040 to 0.060, dpmpp_2m 0.0029 to 0.0032.
FLOOR = {"euler_normal_8": 0.06, "dpmpp2m_karras_8": 0.0035}


@pytest.fixture(scope="module")
def setup():
    from safetensors.torch import load_file
    from v6modules.models.sd15.server import SD15
    torch.set_grad_enabled(False)
    return SD15(CKPT), load_file(str(GOLDEN))


def close(a, b, atol):
    return float((a.float() - b.float()).abs().max()) <= atol


def test_text_encoder(setup):
    m, g = setup
    for key, text in (("p", "a red bicycle leaning on a brick wall, photo"), ("e", "")):
        cond, pooled = m.encode(text)
        assert close(cond, g[f"clip.{key}.cond"], 1e-4)
        assert close(pooled, g[f"clip.{key}.pooled"], 1e-4)


def test_noise_is_comfy_noise():
    gen = torch.manual_seed(42)
    from safetensors.torch import load_file
    noise = torch.randn((1, 4, 32, 32), generator=gen)
    assert torch.equal(noise, load_file(str(GOLDEN))["noise.seed42"])


def test_single_denoiser_calls(setup):
    m, g = setup
    cond = m.encode("a red bicycle leaning on a brick wall, photo")[0]
    for t in (999, 500):
        sigma = g[f"unet.t{t}.sigma"]
        assert torch.equal(m.sampling.sigma(torch.tensor([float(t)])), sigma)
        out = m.model_call(g["noise.seed42"] * sigma.view(1, 1, 1, 1), sigma, cond)
        assert close(out, g[f"unet.t{t}.denoised"], 1e-4)


@pytest.mark.parametrize("name,sampler,schedule", [("euler_normal_8", "euler", "normal"),
                                                   ("dpmpp2m_karras_8", "dpmpp_2m", "karras")])
def test_full_runs_within_comfy_noise_floor(setup, name, sampler, schedule):
    from backend.sampling import guidance, schedules, steppers
    m, g = setup
    cond, uncond = m.encode("a red bicycle leaning on a brick wall, photo")[0], m.encode("")[0]
    sigmas = schedules.SCHEDULES[schedule](m.sampling, 8)
    x = m.sampling.start_noise(sigmas[0], g["noise.seed42"], m.latent_in(torch.zeros(1, 4, 32, 32)))
    x = steppers.STEPPERS[sampler](guidance.cfg(m.model_call, cond, uncond, 7.0, together=False), x, sigmas)
    assert close(m.latent_out(x), g[f"sample.{name}"], FLOOR[name])


def test_image_decoder_and_encoder(setup):
    m, g = setup
    assert close(m.decode(g["sample.euler_normal_8"]), g["vae.decode"], 1e-4)
    assert close(m.encode_image(g["vae.decode"]), g["vae.encode"], 1e-3)
