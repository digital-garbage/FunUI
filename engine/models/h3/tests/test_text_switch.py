"""A module can give the model another whole text, of another length, for some steps."""
import torch

from backend.hooks import RunHooks
from backend.sampling import schedules, steppers
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_map.tests.test_block_map import tiny_h3


def test_another_text_is_read_at_the_steps_it_is_given_for():
    net = tiny_h3(blocks=12)
    gen = torch.Generator().manual_seed(1)
    mine = H3Conditioning(torch.randn(1, 4, 48, generator=gen), torch.ones(4, dtype=torch.long))
    other = (torch.randn(1, 7, 48, generator=gen), torch.ones(7, dtype=torch.long))
    grid = schedules.h3_refine(net.sampling, 4)

    def generate(cond, at=()):
        hooks, seen = RunHooks(), []
        hooks.state.steps = 4

        def switch(step, steps, embeds):
            seen.append(step)
            return other if step in at else None
        hooks.text_switch = switch
        video, _ = net.denoise(cond, [torch.Size([1, 8, 3, 8, 12]), torch.Size([1, 6, 2, 5])], 3, grid, steppers.h3_detail, hooks.stepper(),
                               torch.device("cpu"), wrap=hooks.wrap, state=hooks.state, run_hooks=hooks, note=lambda _: None)
        return video, seen

    plain, seen = generate(mine)
    assert set(seen) == set(range(4)), "asked at every step"
    all_other, _ = generate(mine, at=range(4))
    assert torch.equal(all_other, generate(H3Conditioning(*other))[0])
    mixed, _ = generate(mine, at=(2, 3))
    assert not torch.equal(mixed, plain) and not torch.equal(mixed, all_other)
