"""LTX from the stations to the saved video: tiny random models in real files, everything else as the app runs it."""

import io
import json
import shutil
import threading

import av
import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

from backend.assets import Assets
from backend.jobs import Job
from backend.sampling import schedules
from backend.model_files import Library
from backend.runner import Runner
from client import stations
from engine.models.ltx import dit, server, text_encoder as te
from engine.models.ltx.audio_vae import SoundDecoder
from engine.models.ltx.video_vae import VideoVAE, decode_tiled

sentencepiece = pytest.importorskip("sentencepiece")
pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not installed")

TRANSFORMER = dict(in_channels=128, audio_in_channels=128, num_attention_heads=2, attention_head_dim=16, audio_num_attention_heads=2,
                   audio_attention_head_dim=8, cross_attention_dim=32, audio_cross_attention_dim=16, caption_channels=40,
                   connector_num_attention_heads=2, connector_attention_head_dim=16, audio_connector_num_attention_heads=2,
                   audio_connector_attention_head_dim=8, connector_num_layers=1, caption_proj_before_connector=True,
                   caption_projection_first_linear=False, cross_attention_adaln=True, apply_gated_attention=True,
                   causal_temporal_positioning=True, use_middle_indices_grid=True, rope_type="split")
GEMMA = te.GemmaConfig(vocab_size=262208, hidden_size=16, intermediate_size=24, num_hidden_layers=2, num_attention_heads=2,
                       num_key_value_heads=1, head_dim=8)
VIDEO = {"dims": 3, "latent_channels": 128, "norm_layer": "pixel_norm", "patch_size": 4, "latent_log_var": "uniform",
         "spatial_padding_mode": "zeros", "encoder_base_channels": 8, "decoder_base_channels": 8,
         "encoder_blocks": [["res_x", {"num_layers": 1}], ["compress_space_res", {"multiplier": 2}], ["compress_time_res", {"multiplier": 2}],
                            ["compress_all_res", {"multiplier": 2}], ["compress_all_res", {"multiplier": 1}]],
         "decoder_blocks": [["res_x", {"num_layers": 1}], ["compress_space", {"multiplier": 2}], ["compress_time", {"multiplier": 2}],
                            ["compress_all", {"multiplier": 1}], ["compress_all", {"multiplier": 2}]]}
AUDIO = {"model": {"params": {"ddconfig": {"mel_bins": 64, "z_channels": 8, "out_ch": 2, "ch": 8, "ch_mult": [1, 2, 4],
                                           "num_res_blocks": 1, "attn_resolutions": [], "mid_block_add_attention": False,
                                           "norm_type": "pixel", "causality_axis": "height"}}}}
STAGE = {"resblock": "AMP1", "stereo": True, "use_tanh_at_final": False, "activation": "snakebeta", "use_bias_at_final": False,
         "resblock_kernel_sizes": [3], "resblock_dilation_sizes": [[1, 3, 5]]}
VOCODER = {"vocoder": dict(STAGE, upsample_initial_channel=64, upsample_rates=[5, 2, 2, 2, 2, 2], upsample_kernel_sizes=[11, 4, 4, 4, 4, 4]),
           "bwe": dict(STAGE, upsample_initial_channel=32, upsample_rates=[6, 5, 2, 2, 2], upsample_kernel_sizes=[12, 11, 4, 4, 4],
                       apply_final_activation=False, input_sampling_rate=16000, output_sampling_rate=48000, hop_length=80,
                       n_fft=512, win_size=512, num_mels=64)}


def random_state(module, seed, prefix="", scale=0.1):
    g = torch.Generator().manual_seed(seed)
    out = {}
    for name, value in module.state_dict().items():
        if name.endswith("std-of-means"):
            value = torch.ones_like(value)
        elif name.endswith("mean-of-means"):
            value = torch.zeros_like(value)
        else:
            value = scale * torch.randn(value.shape, generator=g)
        out[prefix + name] = value.contiguous()
    return out


def piece():
    made = io.BytesIO()
    sentencepiece.SentencePieceTrainer.train(
        sentence_iterator=iter(["a red fox runs over the snow", "the quiet sea at night", "rain on a tin roof"] * 20),
        model_writer=made, vocab_size=40, hard_vocab_limit=False, minloglevel=2, bos_id=2, eos_id=1, unk_id=3, pad_id=0)
    return torch.tensor(list(made.getvalue()), dtype=torch.uint8)


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """The five files of a split LTX download, in the folders such files are kept in."""
    root = tmp_path_factory.mktemp("ltx")
    for folder in ("diffusion_models", "text_encoders", "vae"):
        (root / "models" / folder).mkdir(parents=True)
    models = root / "models"
    save_file(random_state(dit.LTXAVModel(**TRANSFORMER, num_layers=2), 0, "model.diffusion_model."),
              models / "diffusion_models" / "ltx_dit.safetensors", metadata={"config": json.dumps({"transformer": TRANSFORMER})})
    gemma = random_state(te.Gemma(GEMMA), 1)
    gemma["spiece_model"] = piece()
    save_file(gemma, models / "text_encoders" / "gemma.safetensors")
    width = GEMMA.hidden_size * (GEMMA.num_hidden_layers + 1)
    save_file(random_state(te.TextProjection(width, 32, 16, hidden_size=16), 2, "text_embedding_projection."),
              models / "text_encoders" / "projection.safetensors")
    save_file(random_state(VideoVAE(VIDEO), 3), models / "vae" / "ltx_video_vae.safetensors", metadata={"config": json.dumps({"vae": VIDEO})})
    save_file(random_state(SoundDecoder(AUDIO, VOCODER), 4), models / "vae" / "ltx_audio_vae.safetensors",
              metadata={"config": json.dumps({"audio_vae": AUDIO, "vocoder": VOCODER})})
    library = Library(models, root / "state", guess_comfy=False)
    library.scan()
    library.hash_all()
    assets = Assets(root / "assets")
    runner = Runner(library, assets, device="cpu")
    decl = runner.families["ltx"][0]
    from client import catalog
    caps = {"backend_version": "6.0.0", "families": {"ltx": decl.to_public()}, "models": library.listing(),
            "modules": sorted(catalog.module_decls())}
    return runner, assets, caps


class Control:
    def __init__(self):
        self.cancel, self.soft, self.steps = threading.Event(), threading.Event(), []

    def check_cancel(self):
        return None

    def progress(self, done, total, stage="sample"):
        if stage == "sample":
            self.steps.append((done, total))


def request(caps, **inputs):
    slots = stations.slots_for("ltx", caps)
    values = {"prompt": {"text": "a red fox"}, "size": {"width": 96, "height": 64, "length": 17}, "sampling": {"seed": 3, "steps": 3}}
    for slot, given in inputs.items():
        if slot in ("two_stage", "ideas", "attention_steering"):                   # a menu module: its settings ride in the settings tree
            tree = json.loads(values.get("settings", {}).get("settings", "{}"))
            values["settings"] = {"settings": json.dumps({**tree, slot: given})}
        else:
            values.setdefault(slot, {}).update(given)
    slots, refused = stations.apply_inputs(slots, values)
    assert not refused, refused
    answer = stations.plan(slots, caps)
    assert answer["queueable"], answer["incomplete"]
    return answer["prompt"]


def run(made, manifest):
    runner, assets, _ = made
    control = Control()
    job = Job(id="job12345", manifest=manifest)
    results = runner(job, control)
    data = assets.path(results["video"][0]).read_bytes()
    with av.open(io.BytesIO(data)) as video:
        frames = [f.to_ndarray(format="rgb24") for f in video.decode(video=0)]
    with av.open(io.BytesIO(data)) as video:
        sound = sum(f.samples for f in video.decode(audio=0))
        rate = 48000 if video.streams.audio[0].codec_context.sample_rate == 48000 else 0
    return np.stack(frames), sound / rate, job, control


def test_the_files_are_told_apart(made):
    fits = {m["name"]: m.get("fits") for m in made[2]["models"]}
    assert fits == {"ltx_dit.safetensors": ["ltx:denoiser"], "gemma.safetensors": ["ltx:text_encoder"],
                    "projection.safetensors": ["ltx:text_projection"], "ltx_video_vae.safetensors": ["ltx:video_vae"],
                    "ltx_audio_vae.safetensors": ["ltx:audio_vae"]}


def test_a_prompt_becomes_a_video_with_sound(made):
    manifest = request(made[2])
    assert manifest["model"]["files"]["text_projection"]["name"] == "projection.safetensors"
    assert manifest["sampling"] == {"steps": 3, "sampler": "euler", "schedule": "ltx_distilled", "cfg": 1.0}
    frames, seconds, job, control = run(made, manifest)
    assert frames.shape == (17, 64, 96, 3) and abs(seconds - 17 / 24) < 0.1
    assert control.steps[-1] == (3, 3)


def test_the_prompt_the_seed_and_the_guidance_reach_the_model(made, monkeypatch):
    seen = []
    real = dit.LTXAVModel.forward

    def spy(self, video, audio, sigma, context, **kw):
        seen.append((context.clone(), video.clone(), float(sigma.reshape(-1)[0]), kw.get("denoise_mask")))
        return real(self, video, audio, sigma, context, **kw)

    monkeypatch.setattr(dit.LTXAVModel, "forward", spy)

    def calls(**inputs):
        seen.clear()
        _f, _s, job, _c = run(made, request(made[2], **inputs))
        return list(seen), job

    plain, _ = calls()
    assert [round(c[2], 4) for c in plain] == [1.0, 0.9833, 0.8479] and plain[0][3] is None
    assert schedules.ltx_distilled(None, 8).tolist() == pytest.approx(schedules.LTX_DISTILLED)
    assert not torch.equal(calls(prompt={"text": "rain at night"})[0][0][0], plain[0][0])
    assert not torch.equal(calls(sampling={"seed": 4})[0][0][1], plain[0][1])
    guided, _ = calls(sampling={"cfg": 3.0, "schedule": "ltx"}, prompt={"negative": "snow"})
    assert len(guided) == 6 and not torch.equal(guided[0][0], guided[1][0])      # the prompt and the negative take turns
    assert len(calls(sampling={"sampler": "consistency"})[0]) == 3
    _, job = calls(prompt={"negative": "snow"})
    assert any("negative prompt was not used" in n for n in job.notes)


def test_a_first_frame_is_kept_at_noise_level_zero(made, monkeypatch):
    runner, assets, caps = made
    picture = io.BytesIO()
    Image.fromarray((np.linspace(0, 255, 64 * 96 * 3).reshape(64, 96, 3)).astype(np.uint8)).save(picture, format="PNG")
    manifest = request(caps)
    manifest["inputs"]["media"] = {"source_image": [{"sha256": assets.put(picture.getvalue(), "image/png"), "name": "start.png"}]}
    seen = []
    real = dit.LTXAVModel.forward

    def spy(self, video, audio, sigma, context, **kw):
        seen.append((video[:, :, 0].clone(), kw["denoise_mask"][:, :, :, 0, 0].clone()))
        return real(self, video, audio, sigma, context, **kw)

    monkeypatch.setattr(dit.LTXAVModel, "forward", spy)
    run(made, manifest)
    assert len(seen) == 3 and all(torch.equal(first, seen[0][0]) for first, _ in seen)
    assert seen[0][1].tolist() == [[[0.0, 1.0, 1.0]]]


def pinned(made, shade, name, **more):
    picture = io.BytesIO()
    Image.new("RGB", (128, 128), (shade, 30, 30)).save(picture, format="PNG")
    return [{"sha256": made[1].put(picture.getvalue(), "image/png"), "name": name, **more}]


def guided(made, monkeypatch, media, **inputs):
    """-> (per model call [(latent, frame, looseness)], noise levels, frames, job)."""
    manifest = request(made[2], **inputs)
    manifest["inputs"]["media"] = media
    seen, real = [], dit.LTXAVModel.forward

    def spy(self, video, audio, sigma, context, **kw):
        seen.append(([(z.clone(), f, loose) for z, f, loose in kw.get("guides") or ()], float(sigma.reshape(-1)[0]), tuple(video.shape[-3:])))
        return real(self, video, audio, sigma, context, **kw)

    with monkeypatch.context() as m:
        m.setattr(dit.LTXAVModel, "forward", spy)
        frames, _seconds, job, _c = run(made, manifest)
    return seen, frames, job


def test_guide_frames_and_the_last_frame_are_pinned_at_their_moments(made, monkeypatch):
    media = {"guide_1": pinned(made, 200, "late.png", at=0.5, strength=0.5), "guide_2": pinned(made, 90, "early.png", at=0.25, strength=1.0),
             "last_image": pinned(made, 20, "end.png"), "source_image": pinned(made, 250, "start.png")}
    seen, frames, job = guided(made, monkeypatch, media, size={"length": 17})
    assert frames.shape[0] == 17 and len(seen) == 3
    for riding, _sigma, _shape in seen:
        assert [(f, loose) for _z, f, loose in riding] == [(6, 0.0), (12, 0.5), (16, 0.0)]
        assert torch.equal(riding[0][0], seen[0][0][0][0]) and riding[0][0].shape[1:3] == (128, 1)
    assert not torch.equal(seen[0][0][1][0], seen[-1][0][1][0]), "a loosely held picture is as noisy as its moment asks"
    assert any("pinned at 0.25 s (1), 0.50 s (0.5), 0.67 s (1)" in n for n in job.notes), job.notes
    plain, bare, _ = guided(made, monkeypatch, {}, size={"length": 17})
    assert not plain[0][0] and not np.array_equal(np.asarray(bare), np.asarray(frames))


def test_a_guide_frame_past_the_end_is_left_out_and_a_broken_one_is_refused(made, monkeypatch):
    seen, _f, job = guided(made, monkeypatch, {"guide_1": pinned(made, 90, "a.png", at=9.0, strength=1.0)}, size={"length": 17})
    assert not seen[0][0] and any("at 9 s lies past the end" in n for n in job.notes)
    for bad in ({"at": -1}, {"at": "1"}, {"at": float("nan")}, {"strength": 0}, {"strength": 2}, {"strength": True}):
        with pytest.raises(Exception, match="guide frame needs"):
            guided(made, monkeypatch, {"guide_1": pinned(made, 90, "a.png", **{"at": 0.1, "strength": 1.0, **bad})}, size={"length": 17})


@pytest.mark.parametrize("resize", ["spectral", "bicubic"])
def test_guide_frames_are_held_in_both_stages(made, monkeypatch, resize):
    media = {"guide_1": pinned(made, 200, "g.png", at=0.3, strength=0.8), "last_image": pinned(made, 20, "end.png")}
    seen, _f, job = guided(made, monkeypatch, media, size={"width": 128, "height": 128, "length": 17},
                           two_stage={"enabled": True, "size": 0.5, "steps": 2, "refine_steps": 1, "resize": resize})
    assert [shape for _g, _s, shape in seen] == [(3, 2, 2), (3, 2, 2), (3, 4, 4)], job.notes
    for riding, _sigma, shape in seen:
        assert [tuple(z.shape[-2:]) for z, _f, _l in riding] == [shape[-2:]] * 2 and [f for _z, f, _l in riding] == [7, 16]


def test_guidance_and_the_consistency_sampler_keep_the_guide_frames(made, monkeypatch):
    media = {"last_image": pinned(made, 20, "end.png")}
    seen, _f, _j = guided(made, monkeypatch, media, size={"length": 17}, sampling={"cfg": 3.0, "schedule": "ltx", "sampler": "consistency"}, prompt={"negative": "snow"})
    assert len(seen) == 6 and all([f for _z, f, _l in riding] == [16] for riding, _s, _v in seen)


def test_an_odd_length_is_rounded_up_and_said(made):
    frames, _seconds, job, _c = run(made, request(made[2], size={"length": 12}))
    assert frames.shape[0] == 17 and any("17 frames where 12 were asked" in n for n in job.notes)


def test_without_a_projection_anywhere_the_run_says_so(made):
    manifest = request(made[2])
    del manifest["model"]["files"]["text_projection"]
    made[0].cache.discard(next(iter(made[0].cache.items), None))
    with pytest.raises(Exception, match="text projection"):
        run(made, manifest)


@pytest.mark.parametrize("sampling", [{"steps": 0}, {"cfg": True}, {"schedule": "h3_refine"}, {"sampler": "dflow_ord1"}, {"other": 1}])
def test_bad_sampling_values_are_refused(sampling):
    with pytest.raises(ValueError):
        server.sampling_settings({"sampling": sampling})


@pytest.mark.parametrize("tile,overlap", [((2, 3, 3), (1, 1, 1)), ((3, 2, 4), (2, 1, 2))])
def test_a_tiled_decode_covers_the_clip_and_matches_where_tiles_cannot_matter(tile, overlap):
    vae = VideoVAE(VIDEO)
    vae.load_state_dict(random_state(vae, 9), strict=True)
    latent = torch.randn(1, 128, 4, 5, 6, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        whole, tiled = vae.decode(latent), decode_tiled(vae, latent, tile=tile, overlap=overlap)
        one = decode_tiled(vae, latent, tile=(4, 5, 6))
    assert tiled.shape == whole.shape and torch.isfinite(tiled).all()
    assert torch.allclose(one, whole, atol=1e-6)

    class Flat:                                          # every piece paints the same value: the blend has no seams or gaps
        def decode(self, piece):
            _b, _c, t, h, w = piece.shape
            return torch.full((1, 3, 8 * t - 7, 32 * h, 32 * w), 0.5)

    assert torch.allclose(decode_tiled(Flat(), latent, tile=tile, overlap=overlap), torch.full_like(whole, 0.5), atol=1e-6)


@pytest.mark.parametrize("fit,corner,middle", [("crop", (255, 0, 0), (0, 255, 0)), ("pad", (0, 0, 0), (0, 255, 0)),
                                               ("stretch", (0, 0, 255), (0, 255, 0))])
def test_the_picked_fit_shapes_the_first_frame_that_is_sent(made, tmp_path, monkeypatch, fit, corner, middle):
    """A wide picture (blue ends, red and green between) for a square clip."""
    from core import config, media
    monkeypatch.setattr(config, "MEDIA_DIR", str(tmp_path / "media"))
    wide = Image.new("RGB", (192, 64), (0, 0, 255))
    wide.paste((255, 0, 0), (48, 0, 144, 64))
    wide.paste((0, 255, 0), (80, 0, 112, 64))
    source = tmp_path / "wide.png"
    wide.save(source)
    monkeypatch.setattr(media, "path_for", lambda _mid: source)
    monkeypatch.setattr(media, "get", lambda _mid: {"width": 192, "height": 64})
    caps = made[2]
    slots = stations.slots_for("ltx", caps)
    slots, refused = stations.apply_inputs(slots, {"size": {"width": 64, "height": 64}, "first_frame": {"media_id": "m1"},
                                                   "source_image": {"fit": fit}, "prompt": {"text": "x"}})
    assert not refused, refused
    item = stations.plan(slots, caps)["prompt"]["inputs"]["media"]["source_image"][0]
    with Image.open(stations.MEDIA_FILES[item["sha256"]]) as sent:
        assert sent.size == (64, 64)
        assert sent.getpixel((1, 1)) == corner and sent.getpixel((32, 32)) == middle
    form = stations.describe(stations.START, caps, "ltx")
    assert [w["name"] for w in form["widgets"]] == ["media_id", "fit", "align"]
    assert any(w["name"] == "cfg" for w in stations.describe(stations.SAMPLING, caps, "ltx")["widgets"])

    if fit == "crop":                                          # which part the crop keeps arrives in the picture that is sent
        kept, _ = stations.apply_inputs(slots, {"source_image": {"align": "left"}})
        item = stations.plan(kept, caps)["prompt"]["inputs"]["media"]["source_image"][0]
        with Image.open(stations.MEDIA_FILES[item["sha256"]]) as sent:
            assert sent.getpixel((32, 32)) == (0, 0, 255)


GEMMA4 = te.GemmaConfig(version=4, vocab_size=64, hidden_size=16, intermediate_size=24, num_hidden_layers=7, num_attention_heads=2,
                        num_key_value_heads=1, head_dim=8, global_head_dim=16)


def tokenizer_json():
    tokenizers = pytest.importorskip("tokenizers")
    inner = tokenizers.Tokenizer(tokenizers.models.WordLevel({"[UNK]": 3, "a": 4, "red": 5, "fox": 6}, unk_token="[UNK]"))
    inner.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    return torch.tensor(list(inner.to_str().encode("utf-8")), dtype=torch.uint8)


@pytest.fixture(scope="module")
def made25(made, tmp_path_factory):
    """An LTX 2.5 download: its Gemma 4 file carries the tokenizer and the projection."""
    root = tmp_path_factory.mktemp("ltx25")
    for folder in ("diffusion_models", "text_encoders", "vae"):
        (root / "models" / folder).mkdir(parents=True)
    models = root / "models"
    old = made[0].library.own
    for name in ("ltx_video_vae.safetensors", "ltx_audio_vae.safetensors"):
        shutil.copy(old / "vae" / name, models / "vae" / name)
    save_file(random_state(dit.LTXAVModel(**TRANSFORMER, num_layers=2), 0, "model.diffusion_model."),
              models / "diffusion_models" / "ltx25_dit.safetensors",
              metadata={"config": json.dumps({"transformer": TRANSFORMER}), "model_version": "2.5.0"})
    gemma = random_state(te.Gemma(GEMMA4), 5)
    gemma["tokenizer_json"] = tokenizer_json()
    width = GEMMA4.hidden_size * (GEMMA4.num_hidden_layers + 1)
    gemma.update(random_state(te.TextProjection(width, 32, 16, hidden_size=16), 6, "text_embedding_projection."))
    save_file(gemma, models / "text_encoders" / "gemma4.safetensors")
    library = Library(models, root / "state", guess_comfy=False)
    library.scan()
    library.hash_all()
    assets = Assets(root / "assets")
    runner = Runner(library, assets, device="cpu")
    caps = dict(made[2], models=library.listing())
    return runner, assets, caps


def test_ltx_25_runs_with_one_text_file(made25):
    fits = {m["name"]: m.get("fits") for m in made25[2]["models"]}
    assert sorted(fits["gemma4.safetensors"]) == ["ltx:text_encoder", "ltx:text_projection"]
    manifest = request(made25[2])
    assert manifest["model"]["files"]["text_encoder"]["name"] == "gemma4.safetensors"
    frames, _, _, control = run(made25, manifest)
    assert frames.shape == (17, 64, 96, 3) and control.steps[-1] == (3, 3)


def test_the_two_generations_of_text_encoder_are_not_mixed(made, made25, tmp_path):
    reader = made25[0].library.own / "diffusion_models" / "ltx25_dit.safetensors"
    with pytest.raises(ValueError, match="reads Gemma 4"):
        server.check_reader(reader, 3)
    server.check_reader(reader, 4)
    server.check_reader(made[0].library.own / "diffusion_models" / "ltx_dit.safetensors", 3)     # says nothing: let through


def two_stages(made, monkeypatch, media=None, caps=None, **given):
    """A staged run: -> (the frames, per model call (video shape, noise level, frames pinned), the job, the control)."""
    caps = caps or made[2]
    values = {"enabled": True, "size": 0.5, "steps": 2, "refine_steps": 1, **given}
    manifest = request(caps, size={"width": 128, "height": 128}, two_stage=values)
    if media:
        manifest["inputs"]["media"] = media
    seen = []
    real = dit.LTXAVModel.forward

    def spy(self, video, audio, sigma, context, **kw):
        mask = kw.get("denoise_mask")
        seen.append((tuple(video.shape[-3:]), round(float(sigma.reshape(-1)[0]), 4), None if mask is None else float(mask[0, 0, 0].max())))
        return real(self, video, audio, sigma, context, **kw)

    monkeypatch.setattr(dit.LTXAVModel, "forward", spy)
    frames, _seconds, job, control = run(made, manifest)
    assert frames.shape == (17, 128, 128, 3)
    return seen, job, control


@pytest.mark.parametrize("resize", ["spectral", "bicubic", "bislerp"])
def test_two_stages_draw_small_then_at_the_full_size(made, monkeypatch, resize):
    seen, job, control = two_stages(made, monkeypatch, resize=resize)
    assert [s for s, _, _ in seen] == [(3, 2, 2), (3, 2, 2), (3, 4, 4)], job.notes
    assert control.steps[-1] == (3, 3) and seen[0][1] == 1.0 and 0 < seen[2][1] < 1
    assert any("first 2 step(s) at latent 2x2 instead of 4x4" in n for n in job.notes)


@pytest.mark.parametrize("sampler", ["consistency", "h3_adaptive", "h3_detail"])
def test_the_consistency_samplers_run_in_one_and_two_stages(made, monkeypatch, sampler):
    seen, job, _ = two_stages(made, monkeypatch, sampler2=sampler)
    assert len(seen) == 3
    frames, *_ = run(made, request(made[2], sampling={"sampler": sampler}))
    assert frames.shape[0] == 17


def test_the_first_frame_is_held_in_both_stages(made, monkeypatch):
    picture = io.BytesIO()
    Image.new("RGB", (128, 128), (200, 30, 30)).save(picture, format="PNG")
    media = {"source_image": [{"sha256": made[1].put(picture.getvalue(), "image/png"), "name": "start.png"}]}
    for resize in ("spectral", "bicubic"):
        seen, job, _ = two_stages(made, monkeypatch, media=media, resize=resize)
        assert [(s, pinned) for s, _, pinned in seen] == [((3, 2, 2), 0.0), ((3, 2, 2), 0.0), ((3, 4, 4), 0.0)], job.notes      # the first frame's mask: nothing moves it


def test_what_ltx_cannot_take_from_two_stages_is_said(made, monkeypatch):
    seen, job, _ = two_stages(made, monkeypatch, finish_by="c2s", scheduler2="h3_balanced")
    assert [s for s, _, _ in seen] == [(3, 2, 2), (3, 2, 2), (3, 4, 4)]
    assert any("MiniMax H3 only" in n for n in job.notes) and any("no scheduler 'h3_balanced'" in n for n in job.notes)


def upscaler_file(root, rational=False):
    from engine.models.ltx import upsampler
    config = {"in_channels": 128, "mid_channels": 32, "num_blocks_per_stage": 1, "dims": 3, "spatial_upsample": True,
              "temporal_upsample": False, "rational_resampler": rational, "spatial_scale": 1.5 if rational else 2.0}
    folder = root / "latent_upscale_models"
    folder.mkdir(exist_ok=True)
    path = folder / f"ltx_up_{int(rational)}.safetensors"
    save_file(random_state(upsampler.LatentUpsampler(config), 9), path, metadata={"config": json.dumps(config)})
    return path


@pytest.mark.parametrize("rational", [False, True])
def test_the_latent_upscaler_enlarges_the_hand_over(made, monkeypatch, rational):
    from engine.models.ltx import upsampler
    runner, assets, caps = made
    path = upscaler_file(runner.library.own, rational)
    runner.library.scan()
    runner.library.hash_all()
    listed = [m for m in runner.library.listing() if m["name"] == path.name]
    assert listed and listed[0]["kind"] == "upscaler", listed
    ran = []
    real = upsampler.Upscaler.funui_latent_upscale
    monkeypatch.setattr(upsampler.Upscaler, "funui_latent_upscale", lambda self, v, scale: ran.append(tuple(v.shape)) or real(self, v, scale))
    caps = {**caps, "models": runner.library.listing()}
    seen, job, _ = two_stages(made, monkeypatch, caps=caps, resize="upscaler", upscaler=listed[0]["sha256"])
    assert ran == [(1, 128, 3, 2, 2)], job.notes
    assert [s for s, _, _ in seen][-1] == (3, 4, 4)


def test_an_upscaler_that_is_not_ltx_is_left_out_and_said(made, monkeypatch):
    runner = made[0]
    folder = runner.library.own / "latent_upscale_models"
    folder.mkdir(exist_ok=True)
    save_file({"x.weight": torch.zeros(2)}, folder / "other.safetensors")
    runner.library.scan()
    runner.library.hash_all()
    listed = next(m for m in runner.library.listing() if m["name"] == "other.safetensors")
    seen, job, _ = two_stages(made, monkeypatch, caps={**made[2], "models": runner.library.listing()}, resize="upscaler",
                              upscaler=listed["sha256"])
    assert any("not an LTX latent upscaler" in n for n in job.notes) and len(seen) == 3


def test_the_decode_is_cut_only_as_much_as_the_room_asks():
    sizes, one = (16, 22, 40), 340
    whole = 121 * 704 * 1280 * one
    assert server._fit_tile(sizes, whole, one) is None
    a_bit_short = server._fit_tile(sizes, whole * 0.9, one)
    assert a_bit_short[0] == 16 and sum(a < b for a, b in zip(a_bit_short, sizes)) == 1       # one cut, not three
    assert server._fit_tile(sizes, 1, one) == (6, 8, 8)
    assert server._fit_tile((2, 4, 4), 1, one) == (2, 4, 4)


def test_a_decode_that_runs_out_of_room_is_done_in_pieces(made, monkeypatch):
    real = VideoVAE.decode
    failed = []

    def once(self, latent):
        if not failed:
            failed.append(1)
            raise torch.OutOfMemoryError("full")
        return real(self, latent)

    monkeypatch.setattr(VideoVAE, "decode", once)
    frames, _seconds, job, _c = run(made, request(made[2]))
    assert frames.shape == (17, 64, 96, 3) and any("decoding it in pieces" in n for n in job.notes)


def test_the_job_says_how_long_each_stage_took(made):
    _frames, _seconds, job, _c = run(made, request(made[2]))
    line = next(n for n in job.notes if n.startswith("Timing"))
    assert all(stage in line for stage in ("encoding the prompt", "sampling", "s per step", "decoding the picture", "decoding the sound", "saving the video"))


def test_decoded_frames_come_over_in_order_and_in_range():
    video = torch.randn(1, 3, 20, 1024, 1024) * 0.8
    assert torch.equal(server._frames(video), ((video[0].movedim(0, -1) + 1) / 2).clamp(0, 1))
    video[0, 1, 18, 3, 3] = float("nan")
    with pytest.raises(FloatingPointError):
        server._frames(video)


WIDE = dict(TRANSFORMER, num_attention_heads=2, attention_head_dim=128, audio_num_attention_heads=2, audio_attention_head_dim=16,
            cross_attention_dim=256, audio_cross_attention_dim=32, connector_attention_head_dim=128, audio_connector_attention_head_dim=16,
            connector_num_attention_heads=2, audio_connector_num_attention_heads=2)


@pytest.fixture(scope="module")
def wide(made, tmp_path_factory):
    """A denoiser with widths the weight formats can take, and blocks enough that some are in the middle."""
    runner = made[0]
    folder = runner.library.own / "diffusion_models"
    path = folder / "ltx_wide.safetensors"
    save_file(random_state(dit.LTXAVModel(**WIDE, num_layers=6), 11, "model.diffusion_model.", scale=0.02), path,
              metadata={"config": json.dumps({"transformer": WIDE})})
    width = GEMMA.hidden_size * (GEMMA.num_hidden_layers + 1)
    projection = runner.library.own / "text_encoders" / "projection_wide.safetensors"
    save_file(random_state(te.TextProjection(width, 256, 32, hidden_size=16), 12, "text_embedding_projection."), projection)
    runner.library.scan()
    runner.library.hash_all()
    return {**made[2], "models": runner.library.listing(), "providers": {"weights": ["stored", *server.WEIGHTS]}}


@pytest.mark.parametrize("weights", ["stored", *server.WEIGHTS])
def test_each_weight_format_runs_on_ltx(made, wide, weights):
    manifest = request(wide, model={"denoiser": "ltx_wide.safetensors", "text_projection": "projection_wide.safetensors",
                                    "weights": weights}, two_stage={"enabled": True, "size": 0.5, "steps": 2, "refine_steps": 1},
                       size={"width": 128, "height": 128})
    assert manifest["model"].get("weights", "stored") == weights
    frames, _seconds, job, _c = run(made, manifest)
    assert frames.shape == (17, 128, 128, 3)
    said = " ".join(job.notes)
    if weights != "stored":
        assert "nothing to convert" not in said and "nothing could be converted" not in said and weights.split("_")[0] in said, job.notes


@pytest.mark.parametrize("weights", server.WEIGHTS)
def test_converted_weights_give_nearly_the_stored_answer(made, wide, weights):
    path = made[0].library.own / "diffusion_models" / "ltx_wide.safetensors"
    stored, converted = server.load_denoiser(path).float(), server.load_denoiser(path).float()
    server.convert_weights(converted, weights, torch.device("cpu"))
    g = torch.Generator().manual_seed(5)
    video, audio = torch.randn(1, 128, 2, 2, 2, generator=g), torch.randn(1, 8, 5, 16, generator=g)
    context = stored.preprocess_text_embeds(torch.randn(1, 8, 256 + 32, generator=g))
    with torch.no_grad():
        want, got = (m(video, audio, torch.tensor([0.7]), context, frame_rate=24.0) for m in (stored, converted))
    for a, b in zip(want, got):
        assert (a - b).norm() / a.norm() < 0.08, weights


@pytest.mark.parametrize("weights", ["int8_fp4", "fp8_rot_fp4"])
def test_the_fp4_copy_serves_the_first_stage_only(made, wide, monkeypatch, weights):
    from backend.quant import FP8RotLinear, Int8RotLinear
    used = []
    for cls in (Int8RotLinear, FP8RotLinear):
        name = "_drafted" if hasattr(cls, "_drafted") else "_fp4"
        real = getattr(cls, name)
        monkeypatch.setattr(cls, name, lambda self, x, real=real: used.append(1) or real(self, x))
    manifest = request(wide, model={"denoiser": "ltx_wide.safetensors", "text_projection": "projection_wide.safetensors",
                                    "weights": weights}, two_stage={"enabled": True, "size": 0.5, "steps": 2, "refine_steps": 1},
                       size={"width": 128, "height": 128})
    made[0].cache.discard(next(iter(made[0].cache.items), None))
    calls = []
    real = dit.LTXAVModel.forward
    monkeypatch.setattr(dit.LTXAVModel, "forward", lambda self, v, *a, **kw: calls.append((tuple(v.shape[-2:]), len(used))) or real(self, v, *a, **kw))
    run(made, manifest)
    counts = [n for _, n in calls] + [len(used)]
    assert [s for s, _ in calls] == [(2, 2), (2, 2), (4, 4)]
    assert counts[1] > counts[0] and counts[2] > counts[1] and counts[3] == counts[2]          # the full-size call used no copy


@pytest.mark.parametrize("merge", [False, True])
def test_a_lora_reaches_int8_layers_merged_or_beside_them(made, wide, monkeypatch, merge):
    runner = made[0]
    folder = runner.library.own / "loras"
    folder.mkdir(exist_ok=True)
    g = torch.Generator().manual_seed(21)
    sd = {}
    for part in ("to_q", "to_v"):
        name = f"diffusion_model.transformer_blocks.2.attn1.{part}"
        sd[f"{name}.lora_A.weight"], sd[f"{name}.lora_B.weight"] = torch.randn(4, 256, generator=g), torch.randn(256, 4, generator=g)
    save_file(sd, folder / "look.safetensors")
    runner.library.scan()
    runner.library.hash_all()
    caps = {**wide, "models": runner.library.listing()}
    sha = next(m["sha256"] for m in caps["models"] if m["name"] == "look.safetensors")
    seen = []
    real = dit.LTXAVModel.forward

    def spy(self, *a, **kw):
        out = real(self, *a, **kw)
        seen.append(out[0].clone())
        return out

    monkeypatch.setattr(dit.LTXAVModel, "forward", spy)

    def first_call(**lora):
        seen.clear()
        given = {"model": {"denoiser": "ltx_wide.safetensors", "text_projection": "projection_wide.safetensors", "weights": "int8"}}
        if lora:
            given["module.lora"] = lora
        _f, _s, job, _c = run(made, request(caps, **given))
        return seen[0], job

    plain, _ = first_call()
    with_it, job = first_call(file_1=sha, strength_1=1.0, merge=merge)
    assert not torch.allclose(with_it, plain, rtol=1e-3), job.notes
    assert torch.equal(first_call()[0], plain)                  # the next run without it is the model as it was


OWN = [["scene", "a wooden boat"], ["scene", "a lighthouse"], ["action", "jumps over a log"], ["sound", "waves on rocks"],
       ["style", "soft morning light"], ["camera", "slow zoom in"]]


def with_ideas(made, monkeypatch, use="add", **inputs):
    """A run with Ideas on: -> (the words each text reading gave the denoiser's text blocks, the job)."""
    manifest = request(made[2], ideas={"enabled": True, "use": use}, **inputs)
    manifest["learned"] = {"ideas": {"ideas": {"own": OWN}}}
    seen = []
    real = dit.LTXAVModel.preprocess_text_embeds
    monkeypatch.setattr(dit.LTXAVModel, "preprocess_text_embeds", lambda self, c: seen.append(c.detach().float().cpu()) or real(self, c))
    frames, _seconds, job, _c = run(made, manifest)
    assert frames.shape[0] == 17
    return seen, job


@pytest.mark.parametrize("use", ["add", "only", "exaggerate", "switch"])
def test_ideas_reach_the_model_through_gemma(made, monkeypatch, use):
    from engine.modules.ideas import associations
    manifest = request(made[2])
    words = []
    real = dit.LTXAVModel.preprocess_text_embeds
    monkeypatch.setattr(dit.LTXAVModel, "preprocess_text_embeds", lambda self, c: words.append(c.detach().float().cpu()) or real(self, c))
    run(made, manifest)
    monkeypatch.setattr(dit.LTXAVModel, "preprocess_text_embeds", real)
    prompt = words[0]
    seen, job = with_ideas(made, monkeypatch, use)
    said = " | ".join(job.notes)
    assert "Ideas added" in said and "error" not in said.lower(), job.notes
    if use == "add":                                                     # the prompt as it was, the ideas' rows after it
        assert seen[0].shape[1] > prompt.shape[1] and torch.allclose(seen[0][:, :prompt.shape[1]], prompt, rtol=1e-2, atol=1e-2)
    else:
        assert seen[0].shape != prompt.shape or not torch.allclose(seen[0], prompt)
    if use == "switch":
        assert any(x.shape == prompt.shape and torch.allclose(x, prompt) for x in seen[1:]), job.notes      # the prompt had its turn


def test_an_ideas_rows_are_what_the_pipeline_makes_of_its_words(made):
    """The rows handed to the model for a phrase are the ones a text holding those words is read into."""
    from engine.models.ltx.reader import Reader, Words
    runner = made[0]
    run(made, request(made[2]))
    model = next(m for m, _names in runner.cache.items.values() if hasattr(m, "projection"))
    words = Words(model.tokenizer)
    reader = Reader(model.text_encoder, model.projection, te.BOS)
    lead, phrase = words.encode_text("A scene with"), words.encode_text(" a wooden boat")
    _states, rows = reader.read([lead + phrase, lead], (1, 2), rows=True)
    whole = te.encode(model.text_encoder, model.projection, [te.BOS, *lead, *phrase])
    torch.testing.assert_close(rows[0, len(lead):].float(), whole[0, 1 + len(lead):].float(), rtol=1e-3, atol=1e-3)


def test_ideas_run_on_ltx_25_too(made25, monkeypatch):
    seen, job = with_ideas(made25, monkeypatch)
    said = " ".join(n for n in job.notes if n.startswith("Ideas"))           # a machine without a video encoder on its card has an "error" of its own
    assert "Ideas added" in said and "error" not in said.lower(), job.notes


def test_the_adapters_run_on_ltx_25_too(made25, monkeypatch, tmp_path):
    from client import learning, taste
    monkeypatch.setattr(taste, "ROOT", tmp_path)
    manifest, _pending, _ = learning.prepare(request(made25[2], attention_steering={"enabled": True, "reader_adapter": True, "motion_adapter": True}))
    job = run(made25, manifest)[2]
    assert {"reader_trial_v1", "motion_trial_v1"} <= set(job.captures["attention_steering"]), job.notes


@pytest.mark.parametrize("beside", [{}, {"two_stage": {"enabled": True, "method": "plain"}}, {"ideas": {"enabled": True, "use": "only"}},
                                    {"sampling": {"cfg": 3.0}}, {"picture": True, "guides": True}], ids=str)
def test_the_adapters_learn_on_ltx(made, monkeypatch, beside):
    """Both change what the model is shown, leave the start picture and the sound's half of the words alone, and come back to be rated."""
    from client import learning, taste
    from engine.modules.attention_steering import adapter, motion_adapter
    monkeypatch.setattr(taste, "ROOT", made[1].root / "taste-adapters")
    for kind in ("attention_steering", adapter.KIND, motion_adapter.KIND):
        taste.clear_kind("default", kind)
    beside, media = dict(beside), {}
    if beside.pop("picture", False):
        picture = io.BytesIO()
        Image.new("RGB", (128, 128), (200, 40, 10)).save(picture, format="PNG")
        media = {"source_image": [{"sha256": made[1].put(picture.getvalue(), "image/png"), "name": "start.png"}]}
    if beside.pop("guides", False):
        media["last_image"] = pinned(made, 20, "end.png")
    clips, words = [], []
    real, read = dit.LTXAVModel.forward, dit.LTXAVModel.preprocess_text_embeds

    def spy(self, video, audio, sigma, *a, **kw):
        clips.append((video.float().clone(), audio.float().clone()))
        return real(self, video, audio, sigma, *a, **kw)

    monkeypatch.setattr(dit.LTXAVModel, "forward", spy)
    monkeypatch.setattr(dit.LTXAVModel, "preprocess_text_embeds", lambda self, c: words.append(c.float().clone()) or read(self, c))

    def go(name, **settings):
        clips.clear(), words.clear()
        asked = request(made[2], attention_steering={"enabled": True, "interpret_exploration": 0., "manual_exploration": True, "interpret": True, **settings},
                        size={"width": 128, "height": 128, "length": 33}, **beside)
        asked["inputs"]["media"] = media
        manifest, pending, _ = learning.prepare(asked)
        if "ideas" in beside:
            manifest["learned"]["ideas"] = {"ideas": {"own": OWN}}
        job = run(made, manifest)[2]
        learning.finish(name, pending, {"captures": job.captures})
        return job, list(clips), list(words)

    _job, bare, said = go("bare")
    taste.clear_kind("default", "attention_steering")
    job, moved, told = go("one", reader_adapter=True, motion_adapter=True)
    note = next(n for n in job.notes if "Steering applied" in n)
    assert "motion adapter" in note and " 0/" not in note.partition("motion adapter")[2].partition("motion strength")[0]
    first, other = bare[0], moved[0]
    assert torch.equal(first[0][:, :, :2 if "source_image" in media else 1], other[0][:, :, :2 if "source_image" in media else 1])
    assert not torch.equal(first[0], other[0]) and torch.equal(first[1], other[1])
    if "sampling" in beside:                                            # both answers of a step see the same clip
        assert all(torch.equal(moved[i][0], moved[i + 1][0]) for i in range(0, len(moved), 2))
    only = "ideas" in beside                                            # the typed prompt is not read, so its reader has nothing to change
    assert torch.equal(said[0], told[0]) is only
    assert torch.equal(said[0][:, :1], told[0][:, :1]) and torch.equal(said[0][..., 32:], told[0][..., 32:])
    taste.rate("one", "liked", grade="great")
    rows = {kind: taste.Handle("default").rows(kind) for kind in (adapter.KIND, motion_adapter.KIND)}
    assert len(rows[motion_adapter.KIND]) == 1 and rows[motion_adapter.KIND][0]["grade"] == "great"
    assert len(rows[adapter.KIND]) == (0 if only else 1)
    assert rows[motion_adapter.KIND][0]["rows"][motion_adapter.TRACK].shape == (3, 6, 4, 110)
    job = go("two", reader_adapter=True, motion_adapter=True)[0]
    note = next(n for n in job.notes if "Steering applied" in n)
    assert "rated trials 1" in note and (only or "1 rated trial" in note)


@pytest.mark.parametrize("beside", [{}, {"two_stage": {"enabled": True, "method": "plain"}}, {"ideas": {"enabled": True, "use": "add"}},
                                    {"ideas": {"enabled": True, "use": "only"}}, {"sampling": {"cfg": 3.0}}, {"picture": True},
                                    {"picture": True, "guides": True}, {"guides": True, "two_stage": {"enabled": True, "method": "plain"}},
                                    {"guides": True, "ideas": {"enabled": True, "use": "add"}}], ids=str)
@pytest.mark.parametrize("settings", [{"enabled": True}, {"enabled": True, "force": True, "force_prompt": 0.5, "force_previous": 1.0, "force_sound": -0.5, "force_structure": 0.5}], ids=["learned", "forced"])
def test_attention_steering_reaches_the_layers_and_comes_back_to_be_rated(made, monkeypatch, settings, beside):
    from client import learning, taste
    from engine.modules.attention_steering import client, ltx
    from engine.modules.attention_steering.tests.test_ltx import clip
    monkeypatch.setattr(taste, "ROOT", made[1].root / "taste-test")
    taste.clear_kind("default", client.KIND)
    for i in range(6):
        taste.capture("default", client.KIND, clip([.1, .05, -.1])["rows"], prompt_id=f"old{i}", keep=client.KEEP)
        taste.rate(f"old{i}", "liked")
    beside, media = dict(beside), {}
    if beside.pop("picture", False):
        picture = io.BytesIO()
        Image.new("RGB", (96, 64), (200, 40, 10)).save(picture, format="PNG")
        media = {"source_image": [{"sha256": made[1].put(picture.getvalue(), "image/png"), "name": "start.png"}]}
    if beside.pop("guides", False):
        media = {**media, "guide_1": pinned(made, 200, "g.png", at=0.3, strength=0.8), "last_image": pinned(made, 20, "end.png")}
    asked, bare = request(made[2], attention_steering=settings, **beside), request(made[2], **beside)
    asked["inputs"]["media"] = bare["inputs"]["media"] = media
    manifest, pending, notes = learning.prepare(asked)
    if "ideas" in beside:
        manifest["learned"]["ideas"] = {"ideas": {"own": OWN}}
    seen = set()
    real = ltx.toward_previous
    monkeypatch.setattr(ltx, "toward_previous", lambda q, k, frames, amount, tokens: seen.add((frames, round(amount, 4))) or real(q, k, frames, amount, tokens))
    plain = run(made, bare)[0]
    frames, _seconds, job, _c = run(made, manifest)
    assert frames.shape == plain.shape and not np.array_equal(frames, plain)
    assert any("Steering applied" in n for n in job.notes), job.notes
    learning.finish("job12345", pending, {"captures": job.captures})
    if settings.get("force"):
        said = next(n for n in job.notes if "Steering applied" in n)
        assert "structure 0" not in said.partition("layers changed")[2]
        assert seen == {(3, 1.0)} and client.KIND not in job.captures
        return
    amounts = np.array(manifest["learned"][client.KIND]["amounts"])
    assert {a for _f, a in seen} == set(amounts[1][[0, 2]]) - {0.}                  # the small model has two blocks
    taste.rate("job12345", "liked")
    newest = taste.Handle("default").rows(client.KIND)[-1]
    assert newest["prompt_id"] == "job12345" and np.allclose(newest["rows"]["focus"], amounts) and "cond" in newest["rows"]
