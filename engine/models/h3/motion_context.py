"""A masked overlap for continuing motion from the preceding shot."""
import torch
import torch.nn.functional as F

from . import references, sampling

FRAMES = 17
VIDEO_STEPS = 5
FPS = 24
AUDIO_STEPS = round(FRAMES * sampling.FRAME_RESCALE)


def load(ctx, model, names, media, width, height, audio_steps):
    """Encode the previous render's tail on the grid of the new shot."""
    video_file = ctx.assets.path(media["motion_context"][0]["sha256"])
    frames = references.load_video(video_file, FRAMES)
    if len(frames) != FRAMES:
        ctx.note("Motion continuity", "The previous clip is too short to carry motion.")
        return None
    frames = references.resize(frames, width, height)
    # The encoder drops the last three tokens of its final chunk. Add a
    # second chunk so all five tokens from the real 17 frames survive.
    padded = torch.cat((frames, frames[-1:].expand(5, -1, -1, -1)), dim=0)
    with ctx.memory.use(names["h3.vae"]):
        video = model.encode_video_frames(padded, ctx.device)[:, :, :VIDEO_STEPS].contiguous()
    if video.shape[2] != VIDEO_STEPS:
        raise ValueError("The video encoder did not give a full motion overlap.")

    audio = None
    if media.get("motion_sound"):
        audio_file = ctx.assets.path(media["motion_sound"][0]["sha256"])
        wave = references.load_audio(audio_file)
        if wave is not None:
            samples = round(FRAMES / FPS * model.audio_vae.sample_rate)
            wave = F.pad(wave[..., :samples], (0, max(0, samples - wave.shape[-1])))
            with ctx.memory.use(names["h3.audio"]):
                audio = model.encode_sound(wave, ctx.device)[..., :audio_steps].contiguous()
            if audio.shape[-1] != audio_steps:
                ctx.note("Motion continuity", "The audio encoder could not fill the overlap. Continuing with picture only.")
                audio = None
        else:
            ctx.note("Motion continuity", "The previous sound could not be read. Continuing with picture only.")
    return video, audio


def for_stage(context, shapes, packed, audio_scale):
    """Prepare the clean prefix and denoiser masks on this stage's grid."""
    video, audio = context
    prefix = video.shape[2]
    _, _, frames, height, width = shapes[0]
    if video.shape[-2:] != (height, width):
        channels = video.shape[1]
        video = F.interpolate(video[0].transpose(0, 1), size=(height, width), mode="bilinear", align_corners=False)
        video = video.transpose(0, 1).reshape(1, channels, prefix, height, width)
    video = video.to(packed)
    video_mask = packed.new_ones((1, 1, frames, height, width))
    video_mask[:, :, :prefix] = 0
    masks = {"denoise_mask": video_mask}
    if audio is not None:
        audio = sampling.scale_audio(audio.to(packed), audio_scale)
        audio_mask = packed.new_ones((1, 1, 1, shapes[1][-1]))
        audio_mask[..., :audio.shape[-1]] = 0
        masks["audio_denoise_mask"] = audio_mask
    return (video, audio), masks


def hold(parts, context, audio_factor=1.0):
    """Replace the held slices while leaving new picture and sound untouched."""
    video, audio = parts
    v, a = context
    video = torch.cat((v, video[:, :, v.shape[2]:]), dim=2)
    if a is not None:
        audio = torch.cat((a * audio_factor, audio[..., a.shape[-1]:]), dim=-1)
    return video, audio
