import pytest
import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import steppers
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.run_meter import server


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("FUNUI_DATA", str(tmp_path))


def test_a_smooth_picture_has_less_grain_than_noise_and_a_still_one_has_no_settling():
    smooth = torch.linspace(0, 1, 8).reshape(1, 1, 1, 1, 8).expand(1, 2, 3, 8, 8).contiguous()
    noisy = torch.randn(1, 2, 3, 8, 8)
    assert server.measure(smooth)[0] < server.measure(noisy)[0]
    assert float(server.measure(noisy, noisy.clone())[2]) == 0.0


def run(seed=3, steps=4):
    model = tiny_h3(blocks=3)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])]
    hooks = RunHooks()
    mr = ModuleRun("run_meter", {}, hooks, None, model=model)
    server.sample(mr)
    hooks.state.steps = steps
    model.denoise(cond, shapes, seed, torch.linspace(1.0, 0.0, steps + 1), steppers.STEPPERS["euler"], hooks.stepper(), torch.device("cpu"),
                  wrap=hooks.wrap, state=hooks.state, run_hooks=hooks)
    return mr.notes[-1]


def test_the_second_run_of_the_same_seed_is_compared_with_the_first():
    first = run()
    assert "step 4/4" in first and "nothing saved to compare with yet" in first
    second = run()
    assert "against the previous run of this seed" in second and "same" in second
    assert "another seed" in run(seed=9)
