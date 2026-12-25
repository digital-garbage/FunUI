"""H3-Image: the family declaration, sizes, a tiny image denoiser through the family's own sampling, and a whole run."""

import contextlib
import types

import pytest
import torch
from PIL import Image

from backend.hooks import RunHooks
from backend.sampling import steppers
from engine.models import h3_image
from engine.models.h3 import dit
from engine.models.h3 import sampling as S
from engine.models.h3.text_encoder import H3Conditioning
from engine.models.h3.tests.test_training_step import TINY, randomize
from engine.models.h3_image import server

IMAGE_TINY = {k: v for k, v in TINY.items() if k != "audio_latents_dim"}


def tiny_image_model(pdd_steps=1, sigmas=(1.0, 0.0)):
    net = dit.MiniMaxH3ImageModel(pdd_sigmas=list(sigmas), pdd_steps=pdd_steps, **IMAGE_TINY, dtype=torch.float32)
    randomize(net)
    net.requires_grad_(False).eval()
    model = server.H3Image.__new__(server.H3Image)
    model.denoiser = net
    model.sampling = S.ModelSamplingImage(list(sigmas))
    return model


def test_the_declaration_is_a_valid_picture_family():
    from shared.contract import read_model, validate_model
    decl = validate_model(read_model(h3_image), source="h3_image")
    assert decl.family == "h3_image" and list(decl.outputs) == ["picture"]
    from backend.runner import model_families
    assert "h3_image" in model_families()


def test_reference_sizes_follow_comfyui():
    assert server.size_short_edge(3000, 2000, 1024, 1024) == (1536, 1024)
    assert server.size_short_edge(3000, 2000, 1024, 2048) == (3008, 1984)         # a short edge of 2000 stays inside 1024 to 2048
    assert server.size_short_edge(100, 100, 1024, 2048) == (1024, 1024)            # never below the low edge


def test_a_tiny_image_denoiser_samples_a_latent_with_and_without_references():
    model = tiny_image_model(pdd_steps=3, sigmas=(1.0, 0.8, 0.5, 0.0))
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shape = torch.Size([1, 8, 1, 4, 4])
    sigmas = torch.tensor([1.0, 0.8, 0.5, 0.0])

    def go(refs=None):
        hooks = RunHooks()
        hooks.state.steps = 3
        return model.denoise(cond, shape, 3, sigmas, steppers.STEPPERS["euler"], hooks.stepper(), torch.device("cpu"),
                             wrap=hooks.wrap, state=hooks.state, run_hooks=hooks, refs=refs)
    plain = go()
    assert plain.shape == shape and torch.isfinite(plain).all() and torch.equal(plain, go())
    ref = [{"kind": "image", "latent_h": 4, "latent_w": 2, "latent": torch.randn(1, 8, 1, 4, 2, generator=torch.Generator().manual_seed(2))}]
    assert not torch.allclose(go(ref), plain)


@pytest.mark.parametrize("kind", ["h3_image", "ph3_image"])
def test_a_whole_run_reads_pictures_in_order_and_saves_a_png(monkeypatch, tmp_path, kind):
    Image.new("RGB", (64, 48), (200, 10, 10)).save(tmp_path / "a", format="PNG")
    Image.new("RGB", (32, 32), (10, 200, 10)).save(tmp_path / "b", format="PNG")
    seen = {}

    class Fake:
        sampling = S.ModelSamplingImage([1.0, 0.0])
        vae_info = types.SimpleNamespace(kind=kind)

        def __init__(self, files, dtype, weights="stored", device=None, check=None):
            self.weights_note = ""

        def parts(self):
            return {}

        def encode(self, prompt, precision="fp32", images=()):
            seen["prompt"] = prompt
            seen["images"] = [tuple(i.shape) for i in images]
            return H3Conditioning(torch.randn(1, 4, 48), torch.tensor([1, 1, 1, 1]))

        def encode_picture(self, image, device):
            return torch.zeros(1, 24, 1, image.shape[1] // 16, image.shape[2] // 16)

        def denoise(self, cond, shape, seed, sigmas, stepper, hooks, device, refs=None, **kw):
            seen["shape"], seen["refs"], seen["sigmas"] = shape, refs, sigmas
            return torch.zeros(shape)

        def decode(self, latent):
            return torch.full((1, 64, 96, 3), 0.5)           # the model squeezes the time axis itself (see test_decode_drops_the_time_axis)

    class Ctx:
        device, dtype, job_id = torch.device("cpu"), torch.float32, "j"
        cache = types.SimpleNamespace(get=lambda k: None, add=lambda k, m, p, stream=None: {"h3i.text": "t", "h3i.dit": "d", "h3i.vae": "v"})
        memory = types.SimpleNamespace(use=lambda n, working_bytes=None: contextlib.nullcontext(), release=lambda n: None)
        model_file = staticmethod(lambda sha: sha)
        assets = types.SimpleNamespace(path=lambda sha: tmp_path / ("a" if sha[0] == "a" else "b"))
        check_cancel = staticmethod(lambda: None)
        progress = staticmethod(lambda d, t: None)
        save = staticmethod(lambda data, kind: (data[:8], kind))
        join = staticmethod(lambda station, **values: None)
        note = staticmethod(lambda source, text: None)

        def __init__(self):
            self.hooks = RunHooks()

    monkeypatch.setattr(server, "H3Image", Fake)
    files = {p: {"name": p, "sha256": "0" * 64} for p in ("denoiser", "text_encoder", "video_vae")}
    m = {"model": {"files": files}, "seed": 1, "sampling": {"steps": 2}, "size": {"width": 96, "height": 64, "length": 1, "fps": 1},
         "inputs": {"prompt": "p", "media": {"reference_1": [{"sha256": "b" * 64, "name": "b.png"}], "source_image": [{"sha256": "a" * 64, "name": "a.png"}]}}}
    out = server.run(m, Ctx())
    assert out["picture"][0][1] == "image/png" and out["picture"][0][0][:4] == b"\x89PNG"
    if kind == "ph3_image":
        assert seen["prompt"] == "Edit <Picture 1>. p"                          # a short instruction becomes an edit of the first picture
        assert seen["images"] == [(1, 64, 64, 3), (1, 32, 32, 3)]               # small pictures keep their size (to the 32 grid) under the 1M-pixel area
    else:
        assert seen["prompt"] == "p"
        assert seen["images"] == [(1, 1024, 1376, 3), (1, 1024, 1024, 3)]       # the start picture first, each at a 1024 short edge
    assert [r["kind"] for r in seen["refs"]] == ["image", "image"] and seen["shape"] == torch.Size([1, 24, 1, 4, 6])
    assert len(seen["sigmas"]) == 3


def test_decode_drops_the_time_axis(monkeypatch):
    from engine.models.h3 import vae as vae_mod
    from engine.models.h3_image import server as srv
    monkeypatch.setattr(vae_mod, "decode_latents", lambda vae, info, latent: torch.zeros(1, 1, 64, 96, 3))
    model = object.__new__(srv.H3Image)
    model.vae, model.vae_info = torch.nn.Linear(1, 1), {}
    assert model.decode(torch.zeros(1, 24, 1, 4, 6)).shape == (1, 64, 96, 3)


def test_a_size_the_model_cannot_make_is_refused_before_anything_is_loaded():
    with pytest.raises(ValueError, match="multiple of 16"):
        server.run({"size": {"width": 1000, "height": 1000}}, None)
