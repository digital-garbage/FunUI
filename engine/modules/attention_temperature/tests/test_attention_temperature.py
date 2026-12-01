"""Randomizer on a tiny H3: the picture changes only when blocks are chosen and the amount is not 0."""

import pytest
import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import steppers
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.attention_temperature import server
from engine.modules.block_map.tests.test_block_map import tiny_h3


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("FUNUI_DATA", str(tmp_path))


def generate(model, **settings):
    hooks = RunHooks()
    run = ModuleRun("attention_temperature", settings, hooks, None, model=model)
    if settings:
        server.sample(run)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])]
    hooks.state.steps = 3
    out = model.denoise(cond, shapes, 3, torch.linspace(1.0, 0.0, 4), steppers.STEPPERS["euler"], hooks.stepper(),
                        torch.device("cpu"), wrap=hooks.wrap, state=hooks.state, run_hooks=hooks)
    return out[0], run


def test_chosen_blocks_change_the_picture_and_others_do_not():
    model = tiny_h3(blocks=6)
    plain, _ = generate(model)
    sharp, run = generate(model, amount=-0.5, blocks="1-3")
    other, _ = generate(model, amount=-0.5, blocks="4-5")
    assert not torch.allclose(plain, sharp) and not torch.allclose(plain, other) and not torch.allclose(sharp, other)
    assert "sharper" in run.notes[-1] and "1-3" in run.notes[-1]


def test_amount_zero_and_no_usable_blocks():
    model = tiny_h3(blocks=4)
    plain, _ = generate(model)
    zero, run = generate(model, amount=0.0, blocks="0-3")
    assert torch.equal(plain, zero) and "nothing" in run.notes[0]
    with pytest.raises(ValueError):
        generate(model, amount=-0.2, blocks="50-60")
