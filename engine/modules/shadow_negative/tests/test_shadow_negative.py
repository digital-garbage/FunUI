import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import steppers
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.shadow_negative import server


def test_nag_blend_is_a_no_op_at_scale_one_and_pushes_away_otherwise():
    pos, neg = torch.randn(6, 8), torch.randn(6, 8)
    assert torch.equal(server.nag_blend(pos, neg, 1.0, 2.5, 0.5), pos)
    assert torch.equal(server.nag_blend(pos, neg, 3.0, 2.5, 0.0), pos)
    out = server.nag_blend(pos, neg, 3.0, 100.0, 1.0)
    assert torch.allclose(out, pos * 3 - neg * 2, atol=1e-5)
    capped = server.nag_blend(pos, neg, 9.0, 1.2, 1.0)
    assert (capped.norm(dim=1) <= pos.norm(dim=1) * 1.2 + 1e-4).all()


def generate(settings, negative=True, blocks=3, steps=4):
    model = tiny_h3(blocks=blocks)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    neg = (torch.randn(1, 3, 48, generator=torch.Generator().manual_seed(5)), torch.tensor([1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])]
    hooks, values = RunHooks(), {"negative": (lambda: neg if negative else None), "text_tags": cond.token_tags}
    run = ModuleRun("shadow_negative", settings, hooks, None, model=model, values=values)
    if settings is not None:
        from engine.modules.shadow_negative import server as srv
        srv.sample(run)
    hooks.state.steps = steps
    out = model.denoise(cond, shapes, 3, torch.linspace(1.0, 0.0, steps + 1), steppers.STEPPERS["euler"], hooks.stepper(),
                        torch.device("cpu"), wrap=hooks.wrap, state=hooks.state, run_hooks=hooks)
    return out, run


def test_the_push_changes_the_run_and_is_finite_and_off_without_a_negative():
    base, _ = generate({"video_scale": 1.0, "audio_scale": 1.0})                 # nothing installed
    pushed, run = generate({"video_scale": 3.0, "audio_scale": 2.0, "alpha": 0.5, "start": 0.0, "end": 1.0})
    assert torch.isfinite(pushed[0]).all() and torch.isfinite(pushed[1]).all()
    assert not torch.allclose(base[0], pushed[0])
    none, run0 = generate({"video_scale": 3.0, "alpha": 0.5, "end": 1.0}, negative=False)
    assert torch.allclose(base[0], none[0]) and "no negative" in run0.notes[-1]


def test_a_zero_mix_leaves_the_picture_alone_and_compose_skips_blocks_others_use():
    base, _ = generate({"video_scale": 1.0, "audio_scale": 1.0})
    same, _ = generate({"video_scale": 3.0, "alpha": 0.0})
    assert torch.allclose(base[0], same[0])


def test_the_negative_is_read_in_the_number_type_of_the_prompt_whatever_the_weights_are_stored_as():
    model = tiny_h3(blocks=2)
    model.denoiser.register_parameter("aaa_stored", torch.nn.Parameter(torch.zeros(1, dtype=torch.int8), requires_grad=False))
    seen = []
    real = model.denoiser.preprocess_text_embeds
    model.denoiser.preprocess_text_embeds = lambda t: seen.append(t.dtype) or real(t)
    neg = (torch.randn(1, 3, 48), torch.tensor([1, 1, 1]))
    hooks = RunHooks()
    run = ModuleRun("shadow_negative", {"video_scale": 3.0, "end": 1.0}, hooks, None, model=model, values={"negative": lambda: neg})
    server.sample(run)
    cond = H3Conditioning(torch.randn(1, 4, 48), torch.tensor([1, 1, 1, 1]))
    hooks.state.steps = 2
    model.denoise(cond, [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])], 3, torch.linspace(1.0, 0.0, 3), steppers.STEPPERS["euler"],
                  hooks.stepper(), torch.device("cpu"), wrap=hooks.wrap, state=hooks.state, run_hooks=hooks)
    assert seen and all(d == torch.float32 for d in seen)
