"""H3 server pieces that need no model files: frame grid, latent sizes, schedule, file writers."""

import pytest
import torch

from v6modules.models.h3 import server
from v6modules.models.h3 import sampling as S


def test_frame_grid_and_latent_sizes_match_comfyui():
    from v6modules.models.h3.tests import ref  # noqa: F401  (loads ComfyUI or skips)
    from comfy_extras import nodes_minimax_h3 as node
    for length in (1, 5, 6, 21, 22, 23, 100, 124, 125, 362, 3600):
        frames, latent_t, audio_t = node.temporal_shape(length)
        got_frames, shapes = server.latent_shapes(640, 384, length)
        assert got_frames == frames
        assert shapes[0] == torch.Size([1, 24, latent_t, 24, 40])
        assert shapes[1] == torch.Size([1, 32, 2, audio_t])


def test_simple_schedule_matches_comfyui():
    from v6modules.models.h3.tests import ref  # noqa: F401
    import comfy.samplers
    from backend.sampling.schedules import SCHEDULES
    ms = S.ModelSamplingAV()
    for steps in (1, 7, 20, 50):
        assert torch.equal(SCHEDULES["simple"](ms, steps), comfy.samplers.simple_scheduler(ms, steps))


def test_settings_are_checked():
    assert server.sampling_settings({})["steps"] == 50
    with pytest.raises(ValueError):
        server.sampling_settings({"sampling": {"cfg": 3.0}})
    with pytest.raises(ValueError):
        server.sampling_settings({"sampling": {"steps": True}})


def test_video_and_sound_files(tmp_path):
    import shutil
    import wave
    import io
    sound = torch.sin(torch.linspace(0, 400, 32000 // 4)).repeat(2, 1) * 0.5
    wav = server.wav_bytes(sound, 32000)
    with wave.open(io.BytesIO(wav)) as w:
        assert (w.getnchannels(), w.getframerate(), w.getnframes()) == (2, 32000, 8000)
    if not shutil.which("ffmpeg"):
        pytest.skip("no ffmpeg")
    data = server.mp4_bytes(torch.rand(6, 64, 96, 3), wav, 24, "job-1")
    assert data[4:8] == b"ftyp"
    path = tmp_path / "v.mp4"
    path.write_bytes(data)
    import subprocess
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type:format_tags=comment",
                            "-of", "default=nw=1", str(path)], capture_output=True, text=True).stdout
    assert "codec_type=video" in probe and "codec_type=audio" in probe and "funui_job=job-1" in probe
