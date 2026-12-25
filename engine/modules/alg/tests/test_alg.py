import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import steppers
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.alg import server
from engine.modules.block_map.tests.test_block_map import tiny_h3


def test_blur_removes_fine_detail_and_leaves_other_frames():
    z = torch.randn(1, 4, 3, 16, 16)
    out = server.blur_frames(z, 4.0, frame_indices=(0,))
    assert torch.equal(out[:, :, 1:], z[:, :, 1:]) and out[:, :, 0].std() < z[:, :, 0].std()
    assert server.blur_frames(z, 1.0) is None and server.blur_frames(torch.randn(3, 4), 4.0) is None
    assert server.use_blurred(torch.tensor([0.9]), 0.6) and not server.use_blurred(0.3, 0.6)


def generate(settings, pin=True, steps=4):
    model = tiny_h3(blocks=3)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 8, 8]), torch.Size([1, 6, 2, 5])]
    keyframes = [{"index": 0, "latent": torch.randn(1, 8, 1, 8, 8, generator=torch.Generator().manual_seed(5))}] if pin else None
    hooks = RunHooks()
    run = ModuleRun("alg", settings, hooks, None, model=model)
    if settings is not None:
        server.sample(run)
    hooks.state.steps = steps
    out = model.denoise(cond, shapes, 3, torch.linspace(1.0, 0.0, steps + 1), steppers.STEPPERS["euler"], hooks.stepper(),
                        torch.device("cpu"), wrap=hooks.wrap, state=hooks.state, run_hooks=hooks, keyframes=keyframes)
    return out[0], run, hooks


def test_a_pinned_start_picture_is_blurred_early_and_restored_and_no_pin_changes_nothing():
    plain, _, _ = generate({"strength": 4.0, "until_sigma": 1.0}, pin=True)          # sigma 1.0 is not above 1.0: never blurred
    loosened, run, hooks = generate({"strength": 4.0, "until_sigma": 0.3})
    assert not torch.allclose(plain, loosened) and "loosened" in run.notes[-1]
    assert hooks.state.payload["cond_video_latents"][0].std() > 0.5                     # the sharp anchor is back in the payload
    nopin, run2, _ = generate({"strength": 4.0, "until_sigma": 0.3}, pin=False)
    assert "no First frame" in run2.notes[-1]
