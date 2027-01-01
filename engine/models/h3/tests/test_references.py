"""H3 references: sizes, ordering, what the encoders get, and a tiny model that reads them."""

import shutil
import subprocess

import numpy as np
import pytest
import torch
from PIL import Image

from engine.models.h3 import references as R


def test_sizes_follow_comfyui():
    assert R.adapt_canvas(1920, 1080) == (1344, 768) and R.adapt_canvas(1080, 1920) == (768, 1344) and R.adapt_canvas(512, 512) == (768, 768)
    assert R.image_size(3000, 2000, 1344, 768, "match") == (1248, 832)
    assert R.image_size(3000, 2000, 1344, 768, "max") == (3008, 1984)
    assert R.image_size(100, 100, 1344, 768, "match") == (96, 96)         # never upscaled, still a multiple of 32


def test_kinds_by_name():
    assert [R.kind_of(n) for n in ("a.PNG", "b.mp4", "c.wav", "noext")] == ["image", "video", "audio", "image"]


def _png(path, w, h):
    Image.fromarray((np.random.rand(h, w, 3) * 255).astype("uint8")).save(path, format="PNG")


def test_the_plan_orders_images_then_clips_then_sound_and_blocks_follow(tmp_path, monkeypatch):
    _png(tmp_path / "a", 200, 100)
    _png(tmp_path / "b", 64, 64)
    wave = torch.zeros(1, 2, 3200)
    clip = torch.rand(30, 40, 60, 3)
    items = [{"path": tmp_path / "x", "name": "x.wav"}, {"path": tmp_path / "v", "name": "v.mp4"},
             {"path": tmp_path / "a", "name": "a.png"}, {"path": tmp_path / "b", "name": "b.png"}]
    monkeypatch.setattr(R, "load_audio", lambda p: wave)
    got = R.plan(items, 124, 128, 64, "match", load=lambda p, n: clip)
    assert [i["type"] for i in got["items"]] == ["image", "image", "audio", "video", "audio"]
    assert [b["kind"] for b in got["blocks"]] == ["image", "image", "video", "audio"]
    video = got["blocks"][2]
    assert video["frames"].shape[0] == 22 and video["latent_h"] * 16 == video["frames"].shape[1]       # 30 frames cut to 17k + 5
    assert got["items"][3]["data"].shape[0] == 2 and got["items"][3]["timestamps"][1] == 0.5          # the text encoder sees 2 frames a second
    assert got["blocks"][0]["latent_w"] * 16 == got["blocks"][0]["frames"].shape[2]


def test_too_many_references_are_refused():
    with pytest.raises(ValueError, match="at most"):
        R.plan([{"path": "p", "name": f"{i}.png"} for i in range(10)], 124, 64, 64)


def test_blocks_become_the_dits_reference_blocks():
    blocks = [{"kind": "image", "frames": torch.zeros(1, 32, 32, 3), "latent_h": 2, "latent_w": 2},
              {"kind": "video", "frames": torch.zeros(5, 32, 32, 3), "latent_h": 2, "latent_w": 2, "sound": torch.zeros(1, 2, 1600)},
              {"kind": "audio", "sound": torch.zeros(1, 2, 800)}]
    out = R.encode_blocks(blocks, lambda f: torch.zeros(1, 8, 2 if f.shape[0] > 1 else 1, 2, 2), lambda w: torch.zeros(1, 6, 2, w.shape[-1] // 800))
    assert [b["kind"] for b in out] == ["image", "video_audio", "audio"]
    assert out[1]["latent_t"] == 2 and out[1]["ref_audio_t"] == 2 and out[2]["ref_audio_t"] == 1
    assert R.encode_blocks(blocks, None, None) == []


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="no ffmpeg")
def test_a_real_clip_and_sound_are_read(tmp_path):
    path = tmp_path / "c.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=30:duration=1", "-f", "lavfi",
                    "-i", "sine=frequency=440:duration=1", "-shortest", "-pix_fmt", "yuv420p", str(path)], check=True)
    frames = R.load_video(path, 100)
    assert frames.shape == (24, 48, 64, 3)                      # resampled to 24 fps
    sound = R.load_audio(path)
    assert sound.shape[:2] == (1, 2) and abs(sound.shape[-1] - 32000) < 2000
    silent = tmp_path / "s.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=24:duration=1", "-pix_fmt", "yuv420p", str(silent)], check=True)
    assert R.load_audio(silent) is None


def test_a_tiny_model_reads_picture_clip_and_sound_references():
    from engine.modules.block_map.tests.test_block_map import tiny_h3
    from engine.models.h3.text_encoder import H3Conditioning
    from backend.hooks import RunHooks
    from backend.sampling import steppers
    model = tiny_h3(blocks=2)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])]
    sigmas = torch.linspace(1.0, 0.0, 3)

    def go(refs):
        hooks = RunHooks()
        hooks.state.steps = 2
        return model.denoise(cond, shapes, 3, sigmas, steppers.STEPPERS["euler"], hooks.stepper(), torch.device("cpu"),
                             wrap=hooks.wrap, state=hooks.state, run_hooks=hooks, refs=refs)[0]
    g = torch.Generator().manual_seed(2)
    refs = [{"kind": "image", "latent_h": 4, "latent_w": 2, "latent": torch.randn(1, 8, 1, 4, 2, generator=g)},
            {"kind": "video_audio", "latent_t": 2, "latent_h": 2, "latent_w": 2, "ref_audio_t": 3,
             "latent": torch.randn(1, 8, 2, 2, 2, generator=g), "audio_latent": torch.randn(1, 6, 2, 3, generator=g)},
            {"kind": "audio", "ref_audio_t": 2, "audio_latent": torch.randn(1, 6, 2, 2, generator=g)}]
    plain, withrefs = go(None), go(refs)
    assert withrefs.shape == plain.shape and torch.isfinite(withrefs).all() and not torch.allclose(plain, withrefs)


def test_a_run_with_reference_roles_encodes_them_and_hands_them_to_the_model(monkeypatch, tmp_path):
    import contextlib
    import types
    from engine.models.h3 import server
    from engine.models.h3 import sampling as S
    seen = {}
    _png(tmp_path / "pic", 100, 100)

    class Fake:
        sampling = S.ModelSamplingAV()
        audio_vae = types.SimpleNamespace(sample_rate=32000)

        def __init__(self, files, dtype, weights="stored", device=None, check=None):
            self.weights_note = ""

        def parts(self):
            return {}

        def encode(self, prompt, precision="fp32", images=(), ref_items=None):
            seen["items"] = ref_items
            return None

        def encode_video_frames(self, frames, device):
            return torch.zeros(1, 24, 1, frames.shape[1] // 16, frames.shape[2] // 16)

        def encode_picture(self, image, device):
            return torch.zeros(1, 24, 1, image.shape[1] // 16, image.shape[2] // 16)

        def denoise(self, cond, shapes, seed, sigmas, stepper, hooks, device, refs=None, **kw):
            seen["refs"], seen["pins"] = refs, kw.get("keyframes")
            return torch.zeros(shapes[0]), torch.zeros(shapes[1])

        def decode(self, video, audio, decoder=None, pixels=None):
            return torch.zeros(22, 64, 96, 3), torch.zeros(2, 100)

    class Ctx:
        device, dtype, job_id = torch.device("cpu"), torch.float32, "j"
        cache = types.SimpleNamespace(get=lambda k: None, add=lambda k, m, p, stream=None: {"h3.text": "t", "h3.dit": "d", "h3.vae": "v", "h3.audio": "a"})
        memory = types.SimpleNamespace(use=lambda n, working_bytes=None: contextlib.nullcontext(), release=lambda n: None)
        model_file = staticmethod(lambda sha: sha)
        assets = types.SimpleNamespace(path=lambda sha: tmp_path / "pic")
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
    m = {"model": {"files": files}, "inputs": {"prompt": "p", "media": {"reference_2": [{"sha256": "b" * 64, "name": "b.png"}], "reference_1": [{"sha256": "a" * 64, "name": "a.png"}]}},
         "seed": 1, "sampling": {"steps": 2}, "size": {"width": 96, "height": 64, "length": 20, "fps": 24}}
    server.run(m, Ctx())
    assert [i["type"] for i in seen["items"]] == ["image", "image"] and len(seen["refs"]) == 2 and seen["refs"][0]["kind"] == "image"

    # A first and a last frame beside them: the model gets all four, and <Picture 1> stays the first reference.
    from PIL import Image
    for name, colour in (("a", 200), ("b", 150), ("f", 100), ("l", 50)):
        Image.new("RGB", (96, 64), (colour,) * 3).save(tmp_path / name, "PNG")
    Ctx.assets = types.SimpleNamespace(path=lambda sha: tmp_path / sha[0])
    told = []
    Ctx.note = staticmethod(lambda source, text: told.append(text))
    m["inputs"]["prompt"] = "the woman of <Picture 1>"
    m["inputs"]["media"].update(source_image=[{"sha256": "f" * 64, "name": "f.png"}], last_image=[{"sha256": "l" * 64, "name": "l.png"}])
    server.run(m, Ctx())
    assert [round(float(i["data"].mean()) * 255) for i in seen["items"]] == [200, 150, 100, 50]
    assert len(seen["refs"]) == 2 and [p["index"] for p in seen["pins"]] == [0, 21]
    assert any("<Picture 1> in the prompt is the first reference picture; the first frame is <Picture 3> and the last frame is <Picture 4>" in t for t in told)

    # The last frame of the scene before never takes the number of a picture the person picked, whatever its own number is.
    look = lambda: [round(float(i["data"].mean()) * 255) for i in seen["items"]]
    m["inputs"]["media"]["reference_1"][0]["carried"] = True
    server.run(m, Ctx())
    assert look() == [150, 200, 100, 50]
    del m["inputs"]["media"]["reference_2"]
    server.run(m, Ctx())
    assert look() == [100, 50, 200] and any(t == "in the prompt, the first frame is <Picture 1> and the last frame is <Picture 2>" for t in told)


def test_a_clips_soundtrack_is_cut_to_the_frames_kept_and_the_store_names_are_sniffed(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "load_audio", lambda p: torch.zeros(1, 2, 32000 * 60))
    got = R.plan([{"path": tmp_path / "v", "name": "v.mp4"}], 124, 128, 64, load=lambda p, n: torch.rand(30, 40, 60, 3))
    assert got["blocks"][0]["sound"].shape[-1] == round(22 * 32000 / 24)
    _png(tmp_path / "hash", 40, 40)                               # the store names a file by its hash: no suffix to go by
    assert R.sniff(tmp_path / "hash") == "image"
    assert R.kind_of("abc", None) is None and R.kind_of("a.png", None) == "image"


def test_the_first_call_at_a_size_is_timed_part_by_part_in_one_line():
    from engine.models.h3.server import _probe_line
    line = _probe_line({"rows": 5000, "layout": 0.05, "embed": 0.2, "blocks": [4.0, 0.1, 0.1, 0.12, 0.1]})
    assert "5000 rows" in line and "block 0 4.00 s" in line and "typical block 0.100 s" in line and "slowest block 0 4.00 s" in line


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_a_large_clip_is_brought_to_size_while_it_is_read(tmp_path):
    path = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=2048x1152:r=24:d=1", str(path)], check=True)
    whole = R.load_video(path, 22)
    fitted = R.load_video(path, 22, R.clip_size)
    assert whole.shape == (22, 1152, 2048, 3) and fitted.shape == (22, 768, 1344, 3)
    assert torch.equal(fitted, R.resize(whole, 1344, 768))          # the same pixels, in the same order
    block = R.plan([{"path": path, "name": "clip.mp4"}], 22, 1344, 768)["blocks"][0]
    assert torch.equal(block["frames"], fitted)
    path.write_bytes(b"not a clip")
    with pytest.raises(ValueError):
        R.load_video(path, 22, R.clip_size)
