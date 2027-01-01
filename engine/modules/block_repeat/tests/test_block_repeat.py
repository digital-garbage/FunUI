import pytest
import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import steppers
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.block_repeat import server


def test_the_step_window_counts_from_either_end():
    assert all(server.in_window(i, 5, 0) for i in range(5))
    assert [i for i in range(5) if server.in_window(i, 5, 2)] == [3, 4] and [i for i in range(5) if server.in_window(i, 5, -2)] == [0, 1]


def generate(settings, blocks=6, steps=4):
    model = tiny_h3(blocks=blocks)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])]
    hooks, counted = RunHooks(), []
    run = ModuleRun("block_repeat", settings, hooks, None, model=model)
    if settings:
        server.sample(run)
    for k in range(blocks):                                                                    # per-block hooks run inside the all-block ones: this counts the blocks that really ran
        hooks.add("block", lambda inner, i, x: (counted.append(i), inner(x))[1], block=k)
    hooks.state.steps = steps
    out = model.denoise(cond, shapes, 3, torch.linspace(1.0, 0.0, steps + 1), steppers.STEPPERS["euler"], hooks.stepper(), torch.device("cpu"),
                        wrap=hooks.wrap, state=hooks.state, run_hooks=hooks)
    return out[0], counted, run


def test_chosen_blocks_run_again_and_change_the_picture():
    plain, base, _ = generate(None)
    out, counted, run = generate({"blocks": "1-2", "times": 2})
    assert not torch.allclose(plain, out) and len(counted) == len(base) + 4 * 2 * 2
    assert "run 3x each" in run.notes[-1]
    out2, counted2, _ = generate({"blocks": "1-2", "steps": 1})
    assert len(counted2) == len(base) + 2 and not torch.allclose(out2, out)


def test_video_only_keeps_text_and_sound_rows_single_pass():
    full, _, _ = generate({"blocks": "1-3"})
    video, _, run = generate({"blocks": "1-3", "video_only": True})
    assert not torch.allclose(full, video) and not run.notes[-1].startswith("could not")
    with pytest.raises(ValueError):
        generate({"blocks": "40-50"})


def test_reading_a_finished_chunk_again_is_not_a_step_to_repeat():
    hooks, calls = RunHooks(), []
    run = ModuleRun("block_repeat", {"blocks": "1", "times": 2}, hooks, None, model=tiny_h3(blocks=3))
    server.sample(run)
    hooks.state.steps = 1
    block = hooks.wrap_block(1, lambda x: (calls.append(1), x)[1])
    hooks.state.reading = True
    block(torch.zeros(2, 4))
    assert len(calls) == 1
    hooks.state.reading = False
    block(torch.zeros(2, 4))
    assert len(calls) == 1 + 3


def test_strength_scales_only_what_the_extra_passes_add():
    def one(strength, times=1, video_only=False):
        hooks = RunHooks()
        run = ModuleRun("block_repeat", {"blocks": "1", "times": times, "strength": strength}, hooks, None, model=tiny_h3(blocks=3))
        server.sample(run)
        hooks.state.steps = 1
        return hooks.wrap_block(1, lambda x: x.add_(1.0))(torch.zeros(2, 4))          # in place, as the real blocks are

    assert torch.equal(one(1.0), torch.full((2, 4), 2.0))
    assert torch.equal(one(0.5), torch.full((2, 4), 1.5))
    assert torch.equal(one(0.0), torch.full((2, 4), 1.0))
    assert torch.equal(one(0.25, times=2), torch.full((2, 4), 1.5))
    full, _, _ = generate({"blocks": "1-3"})
    half, _, run = generate({"blocks": "1-3", "strength": 0.5, "video_only": True})
    plain, _, _ = generate(None)
    assert not torch.allclose(half, full) and not torch.allclose(half, plain) and "strength 0.5" in run.notes[-1]
    assert torch.allclose(generate({"blocks": "1-3", "strength": 0.0})[0], plain, atol=1e-5)
