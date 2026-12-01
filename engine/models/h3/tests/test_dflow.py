"""The distilled flow steppers: order 1 is Euler, order 2 reuses the last answer, the sound is stepped first order."""

import torch

from backend.sampling import steppers


def run(name, answers, hooks=None):
    x = torch.ones(1, 1, 6)
    it = iter(answers)
    return steppers.STEPPERS[name](lambda x, s: next(it), x, torch.tensor([1.0, 0.6, 0.3, 0.0]), hooks)


def test_order_one_is_euler_and_order_two_differs_from_the_second_step_on():
    answers = [torch.full((1, 1, 6), v) for v in (0.5, 0.2, 0.1)]
    assert torch.allclose(run("dflow_ord1", list(answers)), run("euler", list(answers)))
    assert not torch.allclose(run("dflow_ord2", list(answers)), run("euler", list(answers)))
    live = lambda name: steppers.STEPPERS[name](lambda x, s: x * 0.5 + 0.1 * s, torch.ones(1, 1, 6), torch.tensor([1.0, 0.6, 0.3, 0.0]))     # noqa: E731
    assert torch.isfinite(live("dflow_ord2_ab2")).all() and not torch.allclose(live("dflow_ord2_ab2"), live("dflow_ord2"))


def test_the_sound_part_is_stepped_first_order():
    answers = [torch.cat([torch.full((1, 1, 4), v), torch.full((1, 1, 2), v)], -1) for v in (0.5, 0.2, 0.1)]
    split = lambda p: (p[..., :4], lambda v: torch.cat([v, p[..., 4:]], -1))        # noqa: E731
    two = run("dflow_ord2", list(answers), {"video_of": split})
    one = run("dflow_ord1", list(answers))
    assert torch.allclose(two[..., 4:], one[..., 4:]) and not torch.allclose(two[..., :4], one[..., :4])


def test_a_tiny_h3_run_with_each_distilled_flow_stepper_stays_finite():
    from backend.hooks import RunHooks
    from engine.models.h3.text_encoder import H3Conditioning
    from engine.modules.block_map.tests.test_block_map import tiny_h3
    model = tiny_h3(blocks=2)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])]
    outs = {}
    for name in ("euler", "dflow_ord1", "dflow_ord2", "dflow_ord2_ab2"):
        hooks = RunHooks()
        hooks.state.steps = 4
        v, a = model.denoise(cond, shapes, 3, torch.linspace(1.0, 0.0, 5), steppers.STEPPERS[name], hooks.stepper(), torch.device("cpu"),
                             wrap=hooks.wrap, state=hooks.state, run_hooks=hooks)
        assert torch.isfinite(v).all() and torch.isfinite(a).all()
        outs[name] = v
    assert torch.allclose(outs["euler"], outs["dflow_ord1"], atol=1e-5) and not torch.allclose(outs["euler"], outs["dflow_ord2"])
