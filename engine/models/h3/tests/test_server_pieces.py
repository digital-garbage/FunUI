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

        def __init__(self, files, dtype, weights="stored", device=None, check=None):
            self.weights_note = ""
            seen["dtype"] = dtype

        def parts(self):
            return {}

        def encode(self, prompt, precision="fp32", images=()):
            seen["precision"] = precision
            return None

        def denoise(self, cond, shapes, seed, sigmas, stepper, hooks, device, wrap=None, state=None, run_hooks=None, **kw):
            seen["shapes"], seen["steps"] = shapes, len(sigmas) - 1
            return torch.zeros(shapes[0]), torch.zeros(shapes[1])

        def decode(self, video, audio, decoder=None, pixels=None):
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
        note = staticmethod(lambda source, text: None)

        def __init__(self):
            from backend.hooks import RunHooks
            self.hooks = RunHooks()

    monkeypatch.setattr(server, "H3", Fake)
    monkeypatch.setattr(server, "mp4_bytes", lambda *a, **k: b"")
    files = {p: {"name": p, "sha256": "0" * 64} for p in ("denoiser", "text_encoder", "video_vae", "audio_vae")}
    m = {"model": {"files": files}, "inputs": {"prompt": "p"}, "seed": 1, "sampling": {"steps": 3},
         "size": {"width": 96, "height": 64, "length": 20, "fps": 24}}
    out = server.run(m, Ctx())
    assert seen["shapes"][0] == torch.Size([1, 24, 7, 4, 6]) and seen["steps"] == 3 and seen["dtype"] == torch.float32
    assert out == {"video": ["video/mp4"]} and seen["precision"] == "fp32"
    server.run(dict(m, model={"files": files, "text_precision": "bf16"}), Ctx())
    assert seen["precision"] == "bf16"
    with pytest.raises(ValueError, match="text encoder runs in"):
        server.run(dict(m, model={"files": files, "text_precision": "int4"}), Ctx())
    with pytest.raises(ValueError):
        server.run(dict(m, size={"width": 100, "height": 64, "length": 20, "fps": 24}), Ctx())
    with pytest.raises(ValueError, match="24 frames"):
        server.run(dict(m, size={"width": 96, "height": 64, "length": 20, "fps": 30}), Ctx())


def test_mxfp8_follows_the_recipe_and_matches_comfy_kitchen_rounding():
    """The middle blocks' projections become MXFP8; their output equals x and W both rounded to MXFP8."""
    from backend import quant as Q
    from engine.models.h3.server import mxfp8_denoiser

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = torch.nn.Module()
            self.attn.qkv_proj, self.attn.out_proj = torch.nn.Linear(64, 96, bias=False), torch.nn.Linear(32, 64, bias=False)
            self.mlp = torch.nn.Module()
            self.mlp.fc1, self.mlp.fc2 = torch.nn.Linear(64, 128, bias=False), torch.nn.Linear(64, 64, bias=False)

    den = torch.nn.Module()
    den.blocks = torch.nn.ModuleList([Block() for _ in range(7)])
    plain = den.blocks[3].mlp.fc1.weight.detach().clone()
    note = mxfp8_denoiser(den)
    kinds = [type(b.attn.qkv_proj).__name__ for b in den.blocks]
    assert kinds == ["Linear", "Linear", "MXFP8Linear", "MXFP8Linear", "Linear", "Linear", "Linear"] and "8 layers in blocks 2-3" in note
    x = torch.randn(5, 64)
    qx, sx = Q.quantize_mxfp8(x)
    qw, sw = Q.quantize_mxfp8(plain)
    want = x.new_tensor(Q.dequantize_mxfp8(qx, sx)[:5]) @ Q.dequantize_mxfp8(qw, sw).T
    assert torch.allclose(den.blocks[3].mlp.fc1(x), want, atol=1e-5)
    assert (den.blocks[3].mlp.fc1(x) - x @ plain.T).abs().max() < 0.1 * (x @ plain.T).abs().max()


def test_quantize_mxfp8_is_bit_equal_to_comfy_kitchen():
    eager = pytest.importorskip("comfy_kitchen.backends.eager.quantization")
    from backend import quant as Q
    for shape in ((64, 96), (70, 100)):
        x = torch.randn(*shape, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16) * 3
        a, sa = Q.quantize_mxfp8(x)
        b, sb = eager.quantize_mxfp8(x, pad_32x=True)
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)) and torch.equal(sa.view(torch.uint8), sb.view(torch.uint8))


def test_a_schedule_hook_a_module_adds_at_the_sample_station_bends_the_run(monkeypatch):
    import types
    seen = {}

    class Fake:
        sampling = S.ModelSamplingAV()
        audio_vae = types.SimpleNamespace(sample_rate=32000)

        def __init__(self, files, dtype, weights="stored", device=None, check=None):
            self.weights_note = ""

        def parts(self):
            return {}

        def encode(self, prompt, precision="fp32", images=()):
            return None

        def denoise(self, cond, shapes, seed, sigmas, stepper, hooks, device, **kw):
            seen["sigmas"] = sigmas
            return torch.zeros(shapes[0]), torch.zeros(shapes[1])

        def decode(self, video, audio, decoder=None, pixels=None):
            return torch.zeros(22, 64, 96, 3), torch.zeros(2, 100)

    class Ctx:
        device, dtype, job_id = torch.device("cpu"), torch.float32, "j"
        cache = types.SimpleNamespace(get=lambda k: None, add=lambda k, m, p, stream=None: {"h3.text": "t", "h3.dit": "d", "h3.vae": "v", "h3.audio": "a"})
        memory = types.SimpleNamespace(use=lambda n, working_bytes=None: __import__("contextlib").nullcontext(), release=lambda n: None)
        model_file = staticmethod(lambda sha: sha)
        check_cancel = staticmethod(lambda: None)
        progress = staticmethod(lambda d, t: None)
        save = staticmethod(lambda data, kind: kind)
        note = staticmethod(lambda source, text: None)

        def __init__(self):
            from backend.hooks import RunHooks
            self.hooks = RunHooks()

        def join(self, station, values=None, **kw):
            if station == "sample":
                self.hooks.add("schedule", lambda sig: torch.tensor([1.0, 0.4, 0.0]))

    monkeypatch.setattr(server, "H3", Fake)
    monkeypatch.setattr(server, "mp4_bytes", lambda *a, **k: b"")
    files = {p: {"name": p, "sha256": "0" * 64} for p in ("denoiser", "text_encoder", "video_vae", "audio_vae")}
    m = {"model": {"files": files}, "inputs": {"prompt": "p"}, "seed": 1, "sampling": {"steps": 9},
         "size": {"width": 96, "height": 64, "length": 20, "fps": 24}}
    ctx = Ctx()
    server.run(m, ctx)
    assert seen["sigmas"].tolist() == [1.0, pytest.approx(0.4), 0.0] and ctx.hooks.state.steps == 2


def test_full_control_lets_a_run_past_the_guards_it_would_otherwise_refuse(monkeypatch):
    import types

    class Fake:
        sampling = S.ModelSamplingAV()
        audio_vae = types.SimpleNamespace(sample_rate=32000)

        def __init__(self, files, dtype, weights="stored", device=None, check=None):
            self.weights_note = ""

        def parts(self):
            return {}

        def encode(self, prompt, precision="fp32", images=()):
            return None

        def denoise(self, cond, shapes, seed, sigmas, stepper, hooks, device, **kw):
            return torch.zeros(shapes[0]), torch.zeros(shapes[1])

        def decode(self, video, audio, decoder=None, pixels=None):
            return torch.zeros(22, 64, 96, 3), torch.zeros(2, 100)

    class Ctx:
        device, dtype, job_id = torch.device("cpu"), torch.float32, "j"
        cache = types.SimpleNamespace(get=lambda k: None, add=lambda k, m, p, stream=None: {"h3.text": "t", "h3.dit": "d", "h3.vae": "v", "h3.audio": "a"})
        memory = types.SimpleNamespace(use=lambda n, working_bytes=None: __import__("contextlib").nullcontext(), release=lambda n: None)
        model_file = staticmethod(lambda sha: sha)
        check_cancel = staticmethod(lambda: None)
        progress = staticmethod(lambda d, t: None)
        save = staticmethod(lambda data, kind: kind)
        join = staticmethod(lambda station, **values: None)
        note = staticmethod(lambda source, text: None)

        def __init__(self):
            from backend.hooks import RunHooks
            self.hooks = RunHooks()

    monkeypatch.setattr(server, "H3", Fake)
    monkeypatch.setattr(server, "mp4_bytes", lambda *a, **k: b"")
    files = {p: {"name": p, "sha256": "0" * 64} for p in ("denoiser", "text_encoder", "video_vae", "audio_vae")}
    m = {"model": {"files": files}, "inputs": {"prompt": "p"}, "seed": 1, "sampling": {"steps": 300},
         "size": {"width": 80, "height": 64, "length": 20, "fps": 30}}
    with pytest.raises(ValueError):
        server.run(m, Ctx())
    assert server.run(dict(m, settings={"full_control": {"enabled": True}}), Ctx()) == {"video": ["video/mp4"]}
    with pytest.raises(ValueError, match="multiple of 16"):
        server.run(dict(m, size={"width": 90, "height": 64, "length": 20}, settings={"full_control": {"enabled": True}}), Ctx())


def test_save_options_pick_the_encoder_and_fall_back_to_the_cpu():
    import shutil
    assert server.video_codec_args("h265", False, "maximum")[:2] == ["-c:v", "libx265"] and "9" in server.video_codec_args("h265", False, "maximum")
    gpu = server.video_codec_args("h264", True, "standard")
    assert gpu[:2] == ["-c:v", "h264_nvenc"] and "23" in gpu and "-rc" in gpu
    with pytest.raises(ValueError, match="save options"):
        server.mp4_bytes(torch.zeros(5, 32, 32, 3), b"", 24, "j", encode={"codec": "vp9"})
    if not shutil.which("ffmpeg"):
        pytest.skip("no ffmpeg")
    sound = torch.zeros(2, 4000)
    notes = []
    for codec in ("h264", "h265"):
        data = server.mp4_bytes(torch.rand(6, 64, 96, 3), server.wav_bytes(sound, 32000), 24, "j",
                                encode={"encoder": "auto", "codec": codec, "quality": "standard"}, note=notes.append)
        assert data[4:8] == b"ftyp"
    assert any("CPU" in n or "cpu" in n for n in notes)               # no NVENC in this box: it fell back and said so


def test_the_stage_timing_line_names_each_stage_and_the_seconds_per_step():
    from engine.models.h3.server import timing_line
    marks = [("encoding the prompt", 10.0), ("sampling 8 steps at 960x544, 121 frames", 12.0), ("decoding picture and sound", 28.0), ("saving 121 frames at 24 fps", 31.0)]
    line = timing_line(marks, 32.5)
    assert line == ("encoding the prompt: 2.0 s; sampling 8 steps: 16.0 s (2.00 s per step); decoding picture and sound: 3.0 s; saving 121 frames: 1.5 s")


def test_the_timing_line_drops_the_details_of_the_log_lines_and_counts_the_steps_of_the_stages():
    import types
    ctx = types.SimpleNamespace(stage_marks=[])
    for text in ("setting up the run's modules (attention, adapters, schedule)", "placing the weights (host memory: this process 41 GiB, 60 GiB free)",
                 "sampling in stages at 960x544, 121 frames"):
        server._say(ctx, text)
    server._restate(ctx, "sampling 5 steps at 960x544")
    ctx.stage_marks = [(text, 10.0 * i) for i, (text, _at) in enumerate(ctx.stage_marks)]
    assert server.timing_line(ctx.stage_marks, 30.0) == ("setting up the run's modules: 10.0 s; placing the weights: 10.0 s; sampling 5 steps: 10.0 s (2.00 s per step)")


def test_every_saved_video_says_what_its_colours_mean():
    from shared.video import COLOURS
    for codec in server.CODECS:
        for gpu in (True, False):
            assert " ".join(COLOURS) in " ".join(server.video_codec_args(codec, gpu, "high")), (codec, gpu)


def test_a_stuck_encoder_is_ended_and_the_next_one_saves_the_video(monkeypatch, tmp_path):
    real = server.ffmpeg_path()
    fake = tmp_path / "ffmpeg"
    fake.write_text(f'#!/bin/sh\ncase "$*" in *nvenc*) exec sleep 60;; esac\nexec {real} "$@"\n')
    fake.chmod(0o755)
    monkeypatch.setattr(server, "ffmpeg_path", lambda: str(fake))
    monkeypatch.setattr(server, "encode_limit", lambda n, w, h: 2)
    monkeypatch.setattr(server, "_GPU_ENCODER_REFUSED", set())
    said = []
    data = server.mp4_bytes(torch.rand(40, 64, 96, 3), server.wav_bytes(torch.zeros(1, 32000), 32000), 24, "j", {"encoder": "gpu"}, said.append)
    assert data[4:8] == b"ftyp" and "stopped making progress" in said[0]

    from engine.models.h3 import live
    done = live._run([str(fake), "nvenc"], 1, stderr=-1)
    assert done.returncode != 0 and b"stopped" in done.stderr


@pytest.mark.parametrize("codec, missing", [("av1", "Unrecognized option 'svtav1-params'."), ("h265", "Unknown encoder 'libx265'")])
def test_a_format_this_ffmpeg_cannot_write_is_saved_as_h264(monkeypatch, codec, missing):
    from engine.models.h3 import server
    tried, said = [], []

    def encode(pictures, wav, fps, job, args):
        tried.append(args[1])
        if args[1] != "libx264":
            raise ValueError("ffmpeg could not write the video: " + missing)
        return b"video"
    monkeypatch.setattr(server, "_encode_mp4", encode)
    monkeypatch.setattr(server, "_GPU_ENCODER_REFUSED", set())
    assert server.mp4_bytes(None, b"", 24, "j", {"encoder": "cpu", "codec": codec}, said.append) == b"video"
    assert tried == [{"av1": "libsvtav1", "h265": "libx265"}[codec], "libx264"]
    assert len(said) == 1 and "saved as H.264 instead" in said[0] and missing in said[0] and not server._GPU_ENCODER_REFUSED


@pytest.mark.parametrize("paints", [True, False])
def test_steppe_is_left_out_when_the_adapter_paints_the_picture(monkeypatch, paints):
    import contextlib
    from types import SimpleNamespace

    from backend.hooks import RunHooks
    from engine.models.h3 import server
    used, said = [], []
    steppe = SimpleNamespace(steppe=("net", None), steppe_finish=lambda video, h, w, seed: (used.append("steppe"), (video, True))[1])

    class Fake:
        audio_vae, sampling = SimpleNamespace(sample_rate=32000), server.S.ModelSamplingAV()

        def __init__(self, *a, **k):
            self.weights_note = ""

        def parts(self):
            return {}

        def encode(self, *a, **k):
            return None

        def denoise(self, cond, shapes, *a, stages=None, state=None, **k):
            used.append(stages)
            state.pixels = torch.zeros(22, 64, 96, 3) if paints else None
            return [torch.zeros(s) for s in shapes]

        def decode(self, video, audio, decoder=None, pixels=None):
            return torch.zeros(22, 64, 96, 3), torch.zeros(1, 32000)

    class Ctx:
        device, dtype, job_id = torch.device("cpu"), torch.float32, "j"
        cache = SimpleNamespace(get=lambda k: None, add=lambda k, m, p, stream=None: {"h3.text": "t", "h3.dit": "d", "h3.vae": "v", "h3.audio": "a"})
        memory = SimpleNamespace(use=lambda n, working_bytes=None: contextlib.nullcontext(), release=lambda n: None, parts={})
        model_file, check_cancel, progress = staticmethod(lambda sha: sha), staticmethod(lambda: None), staticmethod(lambda d, t: None)
        save, note = staticmethod(lambda data, kind: kind), staticmethod(lambda source, text: said.append(text))

        def __init__(self):
            self.hooks = RunHooks()

        def join(self, station, values=None, **_):
            if station == "sample":
                values["stages"], self.hooks.state.dwd = steppe, paints
    monkeypatch.setattr(server, "H3", Fake)
    monkeypatch.setattr(server, "mp4_bytes", lambda pictures, wav, fps, *a, **k: used.append(fps) or b"")
    files = {p: {"name": p, "sha256": "0" * 64} for p in ("denoiser", "text_encoder", "video_vae", "audio_vae")}
    server.run({"model": {"files": files}, "inputs": {"prompt": "p"}, "seed": 1, "sampling": {"steps": 3},
                "size": {"width": 96, "height": 64, "length": 22, "fps": 24}}, Ctx())
    assert used == ([None, 24] if paints else [steppe, "steppe", 48])
    assert any("nothing for the Steppe upscaler" in text for text in said) is paints
