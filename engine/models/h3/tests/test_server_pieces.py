"""H3 server pieces that need no model files: frame grid, latent sizes, schedule, file writers."""

import pytest
import torch

from engine.models.h3 import server
from engine.models.h3 import sampling as S


def test_frame_grid_and_latent_sizes_match_comfyui():
    from engine.models.h3.tests import ref  # noqa: F401  (loads ComfyUI or skips)
    from comfy_extras import nodes_minimax_h3 as node
    for length in (1, 5, 6, 21, 22, 23, 100, 124, 125, 362, 3600):
        frames, latent_t, audio_t = node.temporal_shape(length)
        got_frames, shapes = server.latent_shapes(640, 384, length)
        assert got_frames == frames
        assert shapes[0] == torch.Size([1, 24, latent_t, 24, 40])
        assert shapes[1] == torch.Size([1, 32, 2, audio_t])


def test_simple_schedule_matches_comfyui():
    from engine.models.h3.tests import ref  # noqa: F401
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
    data = server.mp4_bytes(torch.rand(6, 64, 96, 3), server.wav_bytes(sound[:, :6000], 32000), 24, "job-1")
    assert data[4:8] == b"ftyp"
    path = tmp_path / "v.mp4"
    path.write_bytes(data)
    import subprocess
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,nb_frames:format_tags=comment",
                            "-of", "default=nw=1", str(path)], capture_output=True, text=True).stdout
    assert "codec_type=video\nnb_frames=6" in probe     # every frame kept, even when the sound ends a little early
    assert "codec_type=video" in probe and "codec_type=audio" in probe and "funui_job=job-1" in probe


def test_run_takes_size_and_length_from_the_manifest(monkeypatch):
    import types
    seen = {}

    class Fake:
        sampling = S.ModelSamplingAV()
        audio_vae = types.SimpleNamespace(sample_rate=32000)

        def __init__(self, files, dtype):
            seen["dtype"] = dtype

        def parts(self):
            return {}

        def encode(self, prompt, precision="fp32"):
            seen["precision"] = precision
            return None

        def denoise(self, cond, shapes, seed, sigmas, stepper, hooks, device, wrap=None, state=None):
            seen["shapes"], seen["steps"] = shapes, len(sigmas) - 1
            return torch.zeros(shapes[0]), torch.zeros(shapes[1])

        def decode(self, video, audio, decoder=None):
            return torch.zeros(22, 64, 96, 3), torch.zeros(2, 100)

    class Ctx:
        device, dtype, job_id = torch.device("cpu"), torch.float32, "j"
        cache = types.SimpleNamespace(get=lambda k: None, add=lambda k, m, p, stream=None: {
            "h3.text": "t", "h3.dit": "d", "h3.vae": "v", "h3.audio": "a"})
        memory = types.SimpleNamespace(use=lambda n, working_bytes=None: __import__("contextlib").nullcontext(), release=lambda n: None)
        model_file = staticmethod(lambda sha: sha)
        check_cancel = staticmethod(lambda: None)
        progress = staticmethod(lambda d, t: None)
        save = staticmethod(lambda data, kind: kind)
        join = staticmethod(lambda station, **values: None)

        def __init__(self):
            from backend.hooks import RunHooks
            self.hooks = RunHooks()

    monkeypatch.setattr(server, "H3", Fake)
    monkeypatch.setattr(server, "mp4_bytes", lambda *a: b"")
    files = {p: {"name": p, "sha256": "0" * 64} for p in ("denoiser", "text_encoder", "video_vae", "audio_vae")}
    m = {"model": {"files": files}, "inputs": {"prompt": "p"}, "seed": 1, "sampling": {"steps": 3},
         "size": {"width": 96, "height": 64, "length": 20, "fps": 24}}
    out = server.run(m, Ctx())
    assert seen["shapes"][0] == torch.Size([1, 24, 7, 4, 6]) and seen["steps"] == 3 and seen["dtype"] == torch.float32
    assert out == {"video": ["video/mp4"], "audio": ["audio/wav"]} and seen["precision"] == "fp32"
    server.run(dict(m, model={"files": files, "text_precision": "bf16"}), Ctx())
    assert seen["precision"] == "bf16"
    with pytest.raises(ValueError, match="text encoder runs in"):
        server.run(dict(m, model={"files": files, "text_precision": "int4"}), Ctx())
    with pytest.raises(ValueError):
        server.run(dict(m, size={"width": 100, "height": 64, "length": 20, "fps": 24}), Ctx())
    with pytest.raises(ValueError, match="24 frames"):
        server.run(dict(m, size={"width": 96, "height": 64, "length": 20, "fps": 30}), Ctx())
    monkeypatch.setattr(server, "_host_memory", lambda: 4 << 30)
    with pytest.raises(ValueError, match="shorter or smaller"):
        server.run(dict(m, size={"width": 2048, "height": 2048, "length": 124, "fps": 24}), Ctx())
