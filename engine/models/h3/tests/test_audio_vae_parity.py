"""Parity tests: the torch port in audio_vae.py against ComfyUI's MiniMax H3 audio VAE.

Tiny random config, float32 on CPU, the same random state dict loaded strictly into both.
"""

import os
import sys

import pytest
import torch

COMFY_PATH = os.environ.get("FUNUI_COMFYUI", "comfyui")          # a ComfyUI checkout to compare with
TOL = 1e-5

try:
    if "comfy.cli_args" not in sys.modules:
        sys.path.insert(0, COMFY_PATH)
        sys.argv = [sys.argv[0], "--cpu"]
        import comfy.options
        comfy.options.enable_args_parsing()
    import comfy.ldm.minimax.audio_vae as CA
except Exception:  # ComfyUI missing or not importable
    CA = None

pytestmark = pytest.mark.skipif(CA is None, reason="ComfyUI not available")

from engine.models.h3 import audio_vae as PA  # noqa: E402

# tiny widths; strides, latent channels and the BigVGAN upsample chain keep their real values
CFG = dict(encoder_dim=8, latent_dim=256, decoder_dim=256)


def randomize(module, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for key, t in module.state_dict().items():
            if key.endswith("filter"):
                continue
            r = torch.randn(t.shape, generator=g)
            name = key.rsplit(".", 1)[-1]
            if key.endswith("latents_std"):
                v = 0.5 + r.abs()
            elif name == "alpha" and "encoder" in key:  # Snake1d, linear scale
                v = 0.5 + r.abs()
            elif name in ("alpha", "beta"):  # SnakeBeta, log scale
                v = 0.2 * r
            elif name == "weight" and t.dim() == 1:
                v = 1.0 + 0.1 * r
            elif name == "weight":
                v = r / (t[0].numel() ** 0.5 if "ups" not in key else (t[:, 0].numel() ** 0.5))
            else:
                v = 0.1 * r
            if key == "decoder.conv_post.weight":
                v = v * 0.02  # keep the output away from the [-1, 1] clamp
            t.copy_(v)


@pytest.fixture(scope="module")
def pair():
    c = CA.MiniMaxH3AudioVAE(**CFG).eval()
    m = PA.MiniMaxH3AudioVAE(**CFG).eval()
    randomize(c, 0)
    sd = c.state_dict()
    assert list(sd) == list(m.state_dict())
    m.load_state_dict(sd, strict=True)
    return c, m


def check(name, a, b):
    assert a.shape == b.shape, (name, a.shape, b.shape)
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    d = (a - b).abs().max().item()
    print(f"{name}: max abs diff {d:.3g} (out range {a.min().item():.3f}..{a.max().item():.3f})")
    assert d <= TOL, (name, d)


def wave(*shape, seed):
    return (torch.randn(*shape, generator=torch.Generator().manual_seed(seed)) * 0.3).clamp(-1, 1)


@torch.no_grad()
@pytest.mark.parametrize("length", [800, 2400, 3000, 8000, 12345])
def test_encode(pair, length):
    c, m = pair
    x = wave(2, 2, length, seed=length)  # lengths off the 800 grid get zero padded
    check(f"encode L={length}", c.encode(x), m.encode(x))


@torch.no_grad()
@pytest.mark.parametrize("frames", [1, 2, 5, 17])
def test_decode(pair, frames):
    c, m = pair
    z = torch.randn(2, 32, 2, frames, generator=torch.Generator().manual_seed(frames))
    out = m.decode(z)
    assert out.shape == (2, 2, frames * 800)
    assert out.abs().max() <= 1.0 and out.abs().max() < 0.99
    check(f"decode T={frames}", c.decode(z), out)


@torch.no_grad()
def test_roundtrip(pair):
    c, m = pair
    x = wave(1, 2, 4000, seed=9)
    zc, zm = c.encode(x), m.encode(x)
    check("roundtrip latents", zc, zm)
    check("roundtrip audio", c.decode(zc), m.decode(zm))


def test_state_dict_selection(pair):
    c, m = pair
    sd = c.state_dict()
    assert PA.is_h3_audio_vae_state_dict(sd) and not PA.is_h3_audio_vae_state_dict({"decoder.weight": 0})
    assert m.samples_per_latent == PA.AUDIO_SAMPLES_PER_LATENT == c.samples_per_latent
    assert m.sample_rate == PA.AUDIO_SAMPLE_RATE
