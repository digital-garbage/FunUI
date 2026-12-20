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
