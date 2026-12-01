import contextlib
from types import SimpleNamespace

import pytest
import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import schedules, steppers
from engine.models.h3 import server as h3
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.second_pass import server


class Net(torch.nn.Module):
    """Stands in for the latent upscaler: nearest-neighbour enlargement."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def funui_latent_upscale(self, x, scale=2.0):
        b, c, f, h, w = x.shape
        y = torch.nn.functional.interpolate(x.permute(0, 2, 1, 3, 4).reshape(b * f, c, h, w), scale_factor=scale, mode="nearest")
        return y.reshape(b, f, c, *y.shape[-2:]).permute(0, 2, 1, 3, 4)


def ctx_with(net):
    memory = SimpleNamespace(use=lambda name, **kw: contextlib.nullcontext())
    return SimpleNamespace(model_file=lambda sha: f"/files/{sha}.safetensors", memory=memory,
                           extra=lambda key, load, parts_of: (net, {"two_stage.upscaler": "x"}))


def test_the_module_needs_a_file_and_a_sane_denoise():
    with pytest.raises(ValueError):
        server.sample(ModuleRun("second_pass", {}, RunHooks(), ctx_with(Net()), values={}))
    with pytest.raises(ValueError):
        server.sample(ModuleRun("second_pass", {"upscaler": "abc", "denoise": 0.0}, RunHooks(), ctx_with(Net()), values={}))


def test_sharpen_comes_back_at_the_same_size_and_upscale_stays_larger():
    video, audio = torch.randn(1, 8, 3, 6, 6), torch.randn(1, 6, 2, 5)
    for operation, shape in (("sharpen", (6, 6)), ("upscale", (12, 12))):
        values = {}
        run = ModuleRun("second_pass", {"upscaler": "abc", "operation": operation, "scale": 2.0}, RunHooks(), ctx_with(Net()), values=values)
        server.sample(run)
        out_v, out_a = values["second_pass"]["resample"](video, audio)
        assert tuple(out_v.shape[-2:]) == shape and torch.equal(out_a, audio)


def test_a_second_denoise_starts_from_the_given_clip():
    model = tiny_h3(blocks=2)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])]
    hooks = RunHooks()
    hooks.state.steps = 4
    first = model.denoise(cond, shapes, 3, torch.linspace(1.0, 0.0, 5), steppers.STEPPERS["euler"], hooks.stepper(), torch.device("cpu"),
                          wrap=hooks.wrap, state=hooks.state, run_hooks=hooks)
    low = torch.linspace(0.05, 0.0, 3)                                   # a tiny denoise: the clip is barely noised back
    hooks2 = RunHooks()
    hooks2.state.steps = 2
    again = model.denoise(cond, shapes, 4, low, steppers.STEPPERS["euler"], hooks2.stepper(), torch.device("cpu"), wrap=hooks2.wrap,
                          state=hooks2.state, run_hooks=hooks2, start=first)
    assert torch.isfinite(again[0]).all()
    assert (again[0] - first[0]).abs().mean() < (first[0] - torch.randn_like(first[0])).abs().mean() * 0.5
