import pytest

torch = pytest.importorskip("torch")

from engine.models.h3 import motion_context
from engine.models.h3.server import latent_shapes


@pytest.mark.parametrize("include_sound", [False, True])
def test_motion_holds_only_the_prefix_on_each_stage_grid(include_sound):
    frames, original = latent_shapes(64, 64, 22)
    extended_frames, extended = latent_shapes(64, 64, frames + motion_context.FRAMES)
    assert extended_frames - frames == 17
    assert extended[0][2] - original[0][2] == motion_context.VIDEO_STEPS
    audio_steps = extended[1][-1] - original[1][-1]
    audio = torch.full((1, 32, 2, audio_steps), 2.0) if include_sound else None
    source = (torch.ones(1, 24, 5, 4, 4), audio)
    for side in (2, 4):
        parts = (torch.zeros(*extended[0][:3], side, side), torch.zeros(extended[1]))
        context, masks = motion_context.for_stage(source, [x.shape for x in parts], parts[0], 4.0)
        video, sound = motion_context.hold(parts, context, audio_factor=0.5)
        assert torch.all(video[:, :, :5] == 1) and torch.all(video[:, :, 5:] == 0)
        assert torch.all(masks["denoise_mask"][:, :, :5] == 0)
        assert torch.all(masks["denoise_mask"][:, :, 5:] == 1)
        if include_sound:
            assert torch.all(sound[..., :audio_steps] == 4) and torch.all(sound[..., audio_steps:] == 0)
            assert torch.all(masks["audio_denoise_mask"][..., :audio_steps] == 0)
            assert torch.all(masks["audio_denoise_mask"][..., audio_steps:] == 1)
        else:
            assert sound is parts[1] and "audio_denoise_mask" not in masks


@pytest.mark.parametrize("include_sound", [False, True])
def test_single_stage_denoiser_accepts_motion_overlap(include_sound):
    from backend.sampling import steppers
    from engine.models.h3.text_encoder import H3Conditioning
    from engine.modules.block_map.tests.test_block_map import tiny_h3

    model = tiny_h3(blocks=1)
    cond = H3Conditioning(torch.zeros(1, 4, 48), torch.ones(4, dtype=torch.long))
    shapes = [torch.Size([1, 8, 7, 3, 4]), torch.Size([1, 6, 2, 37])]
    video = torch.ones(1, 8, 5, 3, 4)
    audio = torch.ones(1, 6, 2, 28) if include_sound else None
    got_video, got_audio = model.denoise(cond, shapes, 3, torch.tensor([1.0, 0.5, 0.0]), steppers.STEPPERS["euler"], {}, torch.device("cpu"),
                                         motion=(video, audio))
    assert got_video.shape == shapes[0] and torch.isfinite(got_video).all()
    assert got_audio.shape == shapes[1] and torch.isfinite(got_audio).all()
    torch.testing.assert_close(got_video[:, :, :5], video)
    if audio is not None:
        torch.testing.assert_close(got_audio[..., :28], audio)


@pytest.mark.parametrize("prefix, audio_steps", [(3, 15), (5, 28)])
def test_two_stage_continuation_keeps_previous_chunk_latents(prefix, audio_steps):
    from backend.hooks import RunHooks
    from backend.sampling import schedules, steppers
    from engine.models.h3.text_encoder import H3Conditioning
    from engine.modules.block_map.tests.test_block_map import tiny_h3
    from engine.modules.two_stage.server import Stages

    model = tiny_h3(blocks=2)
    cond = H3Conditioning(torch.zeros(1, 4, 48), torch.ones(4, dtype=torch.long))
    grid = schedules.h3_refine(model.sampling, 8)

    def generate(seed, motion=None):
        hooks = RunHooks()
        length = 2 if motion else 1
        shapes = [torch.Size([1, 8, prefix*length, 8, 12]), torch.Size([1, 6, 2, audio_steps*length])]
        stages = Stages({"steps": 5, "refine_steps": 3, "size": .5}, lambda _: None)
        return model.denoise(cond, shapes, seed, grid, steppers.h3_detail, hooks.stepper(), torch.device("cpu"),
                             wrap=hooks.wrap, state=hooks.state, run_hooks=hooks, stages=stages, motion=motion, note=lambda _: None)

    video, audio = generate(1)
    v, a = generate(2, (video, audio))
    torch.testing.assert_close(v[:, :, :prefix], video)
    torch.testing.assert_close(a[..., :audio_steps], audio)
    assert torch.isfinite(v).all() and torch.isfinite(a).all()
    assert not torch.equal(v[:, :, prefix:], video)
