"""The chunk loop around the H3 run, with a stand-in model: what each chunk is shown, what is announced, what stopping keeps."""

import contextlib
import io
import json
import subprocess
import types
import wave

import pytest
import torch

from backend.jobs import Cancelled
from engine.models.h3 import live, server, sampling as S, stream


def probe(data, tmp_path):
    f = tmp_path / "x.mp4"
    f.write_bytes(data)
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=codec_type,nb_read_frames", "-of", "json", str(f)],
                         capture_output=True, text=True, check=True)
    return {s["codec_type"]: s for s in json.loads(out.stdout)["streams"]}


class Fake:
    sampling = S.ModelSamplingAV()
    audio_vae = types.SimpleNamespace(sample_rate=32000)
    seen = []

    def __init__(self, files, dtype, weights="stored", device=None, check=None):
        self.weights_note = ""

    def parts(self):
        return {}

    def encode(self, prompt, precision="fp32", images=(), **kw):
        return "enc:" + prompt

    def denoise(self, cond, shapes, seed, sigmas, stepper, hooks, device, wrap=None, state=None, run_hooks=None, keyframes=None, **kw):
        Fake.seen.append({"cond": cond, "shapes": [tuple(s) for s in shapes], "seed": seed, "refs": kw.get("refs"), "learn": kw.get("learn", True), "after": len(hooks["step_after"]), "blocks": [(k["index"], k["latent"].shape[2], k.get("audio_latent") is not None) for k in (keyframes or []) if k.get("latent") is not None],
                     "tails": [k["audio_latent"].shape[-1] for k in (keyframes or []) if k.get("latent") is None]})
        g = torch.Generator().manual_seed(seed)
        return torch.randn(shapes[0], generator=g), torch.randn(shapes[1], generator=g)

    def decode_video(self, z, decoder=None, pixels=None):
        return torch.rand(4 * z.shape[2] - 3 * -(-z.shape[2] // 5), 32, 48, 3)

    def decode_sound(self, audio):
        return torch.zeros(2, audio.shape[-1] * 800)


def setup(monkeypatch, cancel_after=None, extra=None):
    Fake.seen = []
    pushed, saved = [], []
    ran = {"steps": 0}

    class Ctx:
        device, dtype, job_id = torch.device("cpu"), torch.float32, "j"
        cache = types.SimpleNamespace(get=lambda k: None, add=lambda k, m, p, stream=None: {"h3.text": "t", "h3.dit": "d", "h3.vae": "v", "h3.audio": "a"})
        memory = types.SimpleNamespace(use=lambda n, working_bytes=None: contextlib.nullcontext(), release=lambda n: None)
        model_file = staticmethod(lambda sha: sha)
        progress = staticmethod(lambda d, t, stage="sample": None)
        note = staticmethod(lambda source, text: saved.append(("note", f"{source}: {text}")))

        def __init__(self):
            from backend.hooks import RunHooks
            self.hooks = RunHooks()

        def check_cancel(self):
            if cancel_after is not None and len(Fake.seen) >= cancel_after:
                raise Cancelled()

        def save(self, data, kind):
            saved.append((kind, data))
            return kind

        def partial(self, data, kind, frames, total, part=False):
            pushed.append((frames, total, data))
            return "sha"

        def join(self, station, values=None, **kw):
            saved.append(("station", station))
            if station == "sample":
                values.update(extra or {"streaming": {"history": 2, "anchor": True, "every": 1}})

    monkeypatch.setattr(server, "H3", Fake)
    return Ctx, pushed, saved


def joined(pushed, tmp_path):
    """The parts the app was sent, joined as the app joins them (no re-encoding) -> ffprobe's answer."""
    names = []
    for k, (_f, _t, data) in enumerate(pushed):
        (tmp_path / f"j{k}.mp4").write_bytes(data)
        names.append(f"file 'j{k}.mp4'\n")
    (tmp_path / "jlist.txt").write_text("".join(names))
    out = tmp_path / "jall.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(tmp_path / "jlist.txt"), "-c", "copy", str(out)], check=True)
    return probe(out.read_bytes(), tmp_path)


def manifest(length=40):
    files = {p: {"name": p, "sha256": "0" * 64} for p in ("denoiser", "text_encoder", "video_vae", "audio_vae")}
    return {"model": {"files": files}, "inputs": {"prompt": "p"}, "seed": 5, "sampling": {"steps": 2}, "size": {"width": 96, "height": 64, "length": length, "fps": 24}}


def test_each_chunk_sees_the_last_finished_ones_and_the_video_is_announced_as_it_grows(monkeypatch, tmp_path):
    Ctx, pushed, saved = setup(monkeypatch)
    out = server.run(manifest(40), Ctx())
    assert out == {"video_parts": ["sha"] * 3}
    assert [s["shapes"][0] for s in Fake.seen] == [(1, 24, 5, 4, 6)] * 3
    assert [s["shapes"][1][-1] for s in Fake.seen] == stream.audio_lengths(3) and sum(stream.audio_lengths(3)) == round(51 * 5 / 3)
    assert Fake.seen[0]["blocks"] == []
    assert Fake.seen[1]["blocks"] == [(-17, 5, True)]
    assert Fake.seen[2]["blocks"] == [(-34, 5, True), (-17, 5, True)]           # the nearest chunk last
    assert len({s["seed"] for s in Fake.seen}) == 3
    assert [(f, t) for f, t, _ in pushed] == [(17, 51), (34, 51), (51, 51)]
    got = joined(pushed, tmp_path)
    assert int(got["video"]["nb_read_frames"]) == 51 and "audio" in got


def test_the_length_note_names_the_length_that_is_made(monkeypatch):
    Ctx, _pushed, saved = setup(monkeypatch)
    server.run(manifest(40), Ctx())
    said = [n for k, n in saved if k == "note" and n.startswith("Length")]
    assert len(said) == 1 and "makes 51 frames where 40 were asked" in said[0], said


def test_the_first_frame_stays_in_view_once_the_first_chunk_is_out_of_it(monkeypatch):
    Ctx, pushed, saved = setup(monkeypatch, extra={"streaming": {"history": 1, "anchor": True, "every": 3}})
    server.run(manifest(85), Ctx())
    assert len(Fake.seen) == 5
    assert Fake.seen[1]["blocks"] == [(-17, 5, True)]                           # chunk 0 is still in view: no anchor needed yet
    assert Fake.seen[2]["blocks"] == [(-34, 1, False), (-17, 5, True)]          # chunk 0 just went out of view: its first latent frame stays
    assert Fake.seen[3]["blocks"] == [(-51, 1, False), (-17, 5, True)]          # the anchor is one latent frame, with no sound
    assert [f for f, _, _ in pushed] == [51, 85]                                # every 3 chunks, and at the end


def test_stop_keeps_what_is_finished(monkeypatch, tmp_path):
    Ctx, pushed, saved = setup(monkeypatch, cancel_after=3)          # the third chunk is stopped right after its steps: dropped, nothing after the steps runs for it
    out = server.run(manifest(85), Ctx())
    assert out == {"video_parts": ["sha"] * 2} and len(Fake.seen) == 3
    assert int(joined(pushed, tmp_path)["video"]["nb_read_frames"]) == 34
    assert any(k == "note" and "stopped after 2 of 5 chunks" in d for k, d in saved)


def test_stop_before_any_frame_is_left_is_a_plain_cancel(monkeypatch):
    """Cut opening took the whole first chunk: there is no video yet to keep."""
    Ctx, pushed, saved = setup(monkeypatch, cancel_after=2)
    c = Ctx()
    c.stations = types.SimpleNamespace(has=lambda *names: True, busy=lambda *names: True)
    plain_join = c.join

    def join(station, values=None, **kw):
        plain_join(station, values=values, **kw)
        if station == "post":
            values["pictures"], values["sound"] = values["pictures"][:0], values["sound"][..., :0]
    c.join = join
    with pytest.raises(Cancelled):
        server.run(manifest(85), c)


def test_stop_before_any_chunk_is_a_plain_cancel(monkeypatch):
    Ctx, pushed, saved = setup(monkeypatch, cancel_after=0)
    with pytest.raises(Cancelled):
        server.run(manifest(40), Ctx())


def test_the_real_model_reads_the_history_blocks_and_their_sound():
    from backend.hooks import RunHooks
    from backend.sampling import steppers
    from engine.models.h3.text_encoder import H3Conditioning
    from engine.modules.block_map.tests.test_block_map import tiny_h3
    model = tiny_h3(blocks=2)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 5, 6, 6]), torch.Size([1, 6, 2, 28])]
    sigmas = torch.linspace(1.0, 0.0, 4)

    def chunk(keyframes):
        hooks = RunHooks()
        hooks.state.steps = 3
        return model.denoise(cond, shapes, 3, sigmas, steppers.STEPPERS["euler"], hooks.stepper(), torch.device("cpu"), wrap=hooks.wrap,
                             state=hooks.state, run_hooks=hooks, keyframes=keyframes)

    v0, a0 = chunk([])
    assert v0.shape == shapes[0] and a0.shape == shapes[1] and torch.isfinite(v0).all()
    past = {"index": -17, "latent": v0, "audio_latent": a0}
    v1, a1 = chunk([past])
    assert v1.shape == shapes[0] and torch.isfinite(v1).all() and torch.isfinite(a1).all()
    assert not torch.allclose(v1, v0), "the past chunk must change what the next one is"
    silent = chunk([{"index": -17, "latent": v0}])[0]
    assert not torch.allclose(v1, silent), "its sound is read too"
    far = chunk([{**past, "index": -170}])[0]
    assert not torch.allclose(v1, far), "where the past sits on the timeline matters"


def test_a_streamed_clip_is_finished_chunk_by_chunk_and_never_encoded_again(monkeypatch):
    Ctx, pushed, saved = setup(monkeypatch)
    c = Ctx()
    c.stations = types.SimpleNamespace(has=lambda *names: True, busy=lambda *names: True)
    seen = []
    plain_join = c.join

    def join(station, values=None, **kw):
        plain_join(station, values=values, **kw)
        if station == "post":
            seen.append((values["chunk"], int(values["pictures"].shape[0]), values["stream"] is not None))
            values["pictures"] = values["pictures"][1:]                     # a finishing module that drops a frame of every chunk
            values["encode"] = {"codec": "h264", "quality": "standard"}
    c.join = join
    out = server.run(manifest(40), c)
    assert out == {"video_parts": ["sha"] * 3} and [s for s in seen] == [(0, 17, True), (1, 17, True), (2, 17, True)]
    assert "save" not in [v for k, v in saved if k == "station"] and not [1 for k, _ in saved if k == "video/mp4"]
    assert [f for f, _t, _d in pushed] == [16, 32, 48]                       # what each part holds is the finished chunk


class Control:
    def __init__(self, soft_after=None, hard_after=None, seen=None):
        import threading
        self.cancel, self.soft, self.soft_ok = threading.Event(), threading.Event(), False
        self.soft_after, self.hard_after = soft_after, hard_after


def test_a_soft_stop_keeps_the_finished_chunks_and_a_hard_stop_keeps_nothing(monkeypatch, tmp_path):
    for level in ("soft", "hard"):
        Ctx, pushed, saved = setup(monkeypatch)
        ctx = Ctx()
        ctx.control = Control()
        real = Fake.denoise

        def denoise(self, *a, _real=real, _ctx=ctx, _level=level, **kw):
            if len(Fake.seen) == 1:                                   # the second chunk is asked for: Stop lands now
                (_ctx.control.soft if _level == "soft" else _ctx.control.cancel).set()
            return _real(self, *a, **kw)
        monkeypatch.setattr(Fake, "denoise", denoise)

        def check():
            ctx.control.cancel.is_set() and (_ for _ in ()).throw(Cancelled())
        ctx.check_cancel = check
        if level == "soft":
            out = server.run(manifest(51), ctx)
            assert out == {"video_parts": ["sha"] * len(out["video_parts"])} and out["video_parts"] and ctx.control.soft_ok
        else:
            with pytest.raises(Cancelled):
                server.run(manifest(51), ctx)
            assert not [1 for k, _ in saved if k == "video/mp4"]
        monkeypatch.setattr(Fake, "denoise", real)


def test_timed_prompts_reach_the_chunk_start_nearest_to_them(monkeypatch):
    """Chunks start every 0.68 s here (0, 0.68, 1.36, 2.04, 2.72): 0.8 s goes to the one at 0.68, 1.5 s to the one at 1.36."""
    Ctx, pushed, saved = setup(monkeypatch, extra={"streaming": {"history": 2, "anchor": True, "every": 1, "timed": [(0.8, "later"), (1.5, "last")]}})
    server.run(manifest(85), Ctx())
    assert [s["cond"] for s in Fake.seen] == ["enc:p", "enc:later", "enc:last", "enc:last", "enc:last"], Fake.seen
    assert [n for k, n in saved if k == "note" and "the prompt is" in n] == ["Streaming: from 0.8 s the prompt is: later", "Streaming: from 1.5 s the prompt is: last"]


def test_modules_are_told_when_a_chunk_reads_another_prompt(monkeypatch):
    Ctx, pushed, saved = setup(monkeypatch)
    values, own = {}, []

    def join(self, station, values=None, _held=values, **kw):
        if station == "sample":
            values["streaming"] = {"history": 2, "anchor": True, "every": 1, "timed": [(0.8, "later")]}
            _held["now"] = values

    plain = Fake.denoise

    def denoise(self, *args, **kw):
        own.append(values["now"]["own_prompt"])
        return plain(self, *args, **kw)

    monkeypatch.setattr(Ctx, "join", join)
    monkeypatch.setattr(Fake, "denoise", denoise)
    server.run(manifest(85), Ctx())
    assert own == [True, False, False, False, False]


def test_timed_prompts_are_read_and_checked():
    assert stream.parse_timed("30: b\n1:30: c\n\n5s: a") == [(5.0, "a"), (30.0, "b"), (90.0, "c")]
    with pytest.raises(ValueError, match="line 2"):
        stream.parse_timed("30: b\nnonsense")
    assert [stream.prompt_at([(5.0, "a"), (30.0, "b")], t) for t in (0, 4.9, 5, 29.9, 30, 99)] == [-1, -1, 0, 0, 1, 1]


def test_with_the_cache_each_chunk_leaves_the_history_out_and_one_commit_follows_each_finished_chunk(monkeypatch):
    from engine.models.h3.spark.cache import HistoryCache
    cache = HistoryCache()
    cache.blocks[0] = (torch.zeros(1, 1, 1, 1), torch.zeros(1, 1, 1, 1))
    Ctx, pushed, saved = setup(monkeypatch, extra={"streaming": {"history": 2, "anchor": True, "every": 1, "cache": cache}})
    server.run(manifest(40), Ctx())
    steps = [s["blocks"] for s in Fake.seen]
    # chunk 0, commit for chunk 1, chunk 1, commit for chunk 2, chunk 2
    assert steps == [[], [(-17, 5, True)], [], [(-34, 5, True), (-17, 5, True)], []]
    assert [s["learn"] for s in Fake.seen] == [True, False, True, False, True], "nothing is measured on a call whose answer is thrown away"
    assert [s["after"] > 0 for s in Fake.seen] == [True, False, True, False, True], "and no step hook takes it for a step of the clip"
    assert not cache.blocks and not cache.live and not cache.capturing, "the cache is emptied when the run ends"
    assert any("a chunk on average" in n for k, n in saved if k == "note")


def test_continue_wording_leads_every_chunk_after_the_first(monkeypatch):
    Ctx, pushed, saved = setup(monkeypatch, extra={"streaming": {"history": 2, "anchor": True, "every": 1, "continue_wording": True, "timed": [(1.5, "last")]}})
    server.run(manifest(85), Ctx())
    lead = stream.CONTINUES
    assert [s["cond"] for s in Fake.seen] == ["enc:p", "enc:" + lead + "p", "enc:" + lead + "last", "enc:" + lead + "last", "enc:" + lead + "last"]


def test_rows_a_module_added_to_the_prompt_reach_chunks_with_another_wording(monkeypatch):
    from collections import namedtuple
    Cond, asked = namedtuple("Cond", "embeds token_tags"), []
    monkeypatch.setattr(Fake, "encode", lambda self, prompt, *a, **kw: Cond(torch.zeros(1, len(prompt), 4), torch.ones(len(prompt), dtype=torch.long)))
    Ctx, pushed, saved = setup(monkeypatch)

    def join(self, station, values=None, **kw):
        if station == "sample":
            values["streaming"] = {"history": 2, "anchor": True, "every": 1, "continue_wording": True, "timed": [(1.5, "last")]}
            values["with_ideas"] = lambda text, embeds, tags: asked.append(text) or (torch.cat([embeds, torch.ones(1, 7, 4)], 1), torch.ones(embeds.shape[1] + 7, dtype=torch.long))

    monkeypatch.setattr(Ctx, "join", join)
    server.run(manifest(85), Ctx())
    lead = stream.CONTINUES
    sizes = [1, len(lead + "p") + 7] + [len(lead + "last") + 7] * 3
    assert [(s["cond"].embeds.shape[1], len(s["cond"].token_tags)) for s in Fake.seen] == [(n, n) for n in sizes]
    assert asked == ["p", "last"]                    # without the lead, which says nothing about the video


def test_the_growing_video_decodes_each_chunks_sound_once_with_the_chunk_before_as_context():
    from engine.models.h3 import stream
    calls = []

    class M:
        def decode_sound(self, audio):
            calls.append(audio.shape[-1])
            return torch.arange(audio.shape[-1] * 800, dtype=torch.float32).expand(2, -1)

    first = stream.window_sound(M(), None, torch.zeros(1, 32, 2, 21))
    second = stream.window_sound(M(), torch.zeros(1, 32, 2, 21), torch.zeros(1, 32, 2, 22))
    assert calls == [21, 43] and first.shape[-1] == 21 * 800 and second.shape[-1] == 22 * 800
    assert second[0, 0] == 21 * 800                     # the tail: the chunk's own share of the window


def test_the_chunk_length_setting_changes_the_latent_frames_and_the_pixel_stride(monkeypatch):
    Ctx, pushed, saved = setup(monkeypatch, extra={"streaming": {"history": 1, "anchor": False, "every": 1, "chunk": 3}})
    server.run(manifest(36), Ctx())
    assert stream.chunk_frames(3) == 9 and stream.chunk_frames(5) == 17
    assert [stream.chunk_frames(n) for n in (8, 10, 32, 37)] == [26, 34, 107, 124], "a block of 5 latent frames is 17 frames, whatever the chunk length"
    assert [s["shapes"][0] for s in Fake.seen] == [(1, 24, 3, 4, 6)] * 4
    assert Fake.seen[1]["blocks"] == [(-9, 3, True)]
    assert [(f, t) for f, t, _ in pushed] == [(9, 36), (18, 36), (27, 36), (36, 36)]


def test_each_chunk_is_decoded_alone_unless_the_seam_is_decoded_jointly(monkeypatch):
    sizes = []
    real = Fake.decode_video
    Fake.decode_video = lambda self, z, decoder=None, pixels=None: (sizes.append(z.shape[2]), real(self, z))[1]
    try:
        Ctx, pushed, saved = setup(monkeypatch)
        server.run(manifest(40), Ctx())
        assert sizes == [5, 5, 5]
        sizes.clear()
        Ctx, pushed, saved = setup(monkeypatch, extra={"streaming": {"history": 2, "anchor": True, "every": 1, "seam": "joint"}})
        server.run(manifest(40), Ctx())
        assert sizes == [5, 10, 10]
    finally:
        Fake.decode_video = real



def test_the_sound_in_view_is_all_the_tail_or_nothing():
    done = [{"video": torch.zeros(1, 24, 5, 4, 6), "audio": torch.randn(1, 32, 2, 28)} for _ in range(2)]
    blocks = lambda sound: stream.history_blocks(done, 2, 2, False, 17, sound)
    assert [(b["index"], "audio_latent" in b) for b in blocks("all")] == [(-34, True), (-17, True)]
    assert [(b["index"], "audio_latent" in b) for b in blocks("none")] == [(-34, False), (-17, False)]
    tail = blocks("tail")
    assert [("latent" in b, "audio_latent" in b) for b in tail] == [(True, False), (True, False), (False, True)]
    assert tail[-1]["audio_latent"].shape[-1] == stream.SOUND_TAIL and torch.equal(tail[-1]["audio_latent"], done[1]["audio"][..., -stream.SOUND_TAIL:])
    assert abs(tail[-1]["index"] * stream.FRAME_RESCALE - (-17 * stream.FRAME_RESCALE + 28 - stream.SOUND_TAIL)) < 1e-9


def test_by_default_every_chunk_reads_only_the_jobs_own_prompt_and_the_timed_lines(monkeypatch):
    Ctx, pushed, saved = setup(monkeypatch, extra={"streaming": {"history": 2, "anchor": True, "every": 1, "timed": [(0.5, "later")]}})
    server.run(manifest(60), Ctx())
    assert [s["cond"] for s in Fake.seen][0] != "enc:later" and all(not str(s["cond"]).startswith("enc:The video continues") for s in Fake.seen)
    assert [s["cond"] for s in Fake.seen] == ["enc:p", "enc:later", "enc:later", "enc:later"]


def test_the_start_picture_of_past_chunks_can_be_left_out_and_the_rest_keeps_its_place():
    from engine.models.h3 import dit
    done = [{"video": torch.zeros(1, 24, 5, 4, 6), "audio": torch.zeros(1, 32, 2, 28)}]
    cut = stream.history_blocks(done, 1, 1, False, 17, "all", first=False)
    assert [(b["index"], b.get("latent", torch.zeros(1, 1, 0)).shape[2], "audio_latent" in b, b.get("phase", 0)) for b in cut] == [(-16, 4, False, 1), (-17, 0, True, 0)]
    whole = dit._video_t_grid(5, 0.0)
    assert torch.equal(dit._video_t_grid(4, 0.0 + float(whole[1]), 1), whole[1:]), "the four latent frames start where they did in the whole chunk"


def test_with_no_post_or_save_module_the_run_ends_with_its_parts_for_the_app_to_join(monkeypatch, tmp_path):
    Ctx, pushed, saved = setup(monkeypatch)
    c = Ctx()
    c.stations = types.SimpleNamespace(has=lambda *names: False)
    out = server.run(manifest(40), c)
    assert out == {"video_parts": ["sha"] * 3} and not [v for k, v in saved if k == "station" and v == "post"]
    assert [f for f, _t, _d in pushed] == [17, 34, 51]
    listing = tmp_path / "list.txt"
    names = []
    for k, (_f, _t, data) in enumerate(pushed):
        (tmp_path / f"p{k}.mp4").write_bytes(data)
        names.append(f"file 'p{k}.mp4'\n")
    listing.write_text("".join(names))
    joined = tmp_path / "all.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(joined)], check=True)
    got = probe(joined.read_bytes(), tmp_path)
    assert int(got["video"]["nb_read_frames"]) == 51 and "audio" in got


def test_the_parts_the_backend_sends_are_each_playable_and_join_to_the_whole_clip(tmp_path):
    from engine.models.h3 import live, server as h3
    import wave
    import io
    video = live.LiveVideo(24, "j")
    try:
        def wav(frames):
            buf = io.BytesIO()
            with wave.open(buf, "wb") as w:
                w.setnchannels(2), w.setsampwidth(2), w.setframerate(32000)
                w.writeframes(b"\x00\x00" * 2 * int(32000 * frames / 24))
            return buf.getvalue()
        for _ in range(3):
            video.add(torch.rand(17, 32, 48, 3), wav(17))
        first = video.part()
        video.add(torch.rand(17, 32, 48, 3), wav(17))
        second = video.part()
        assert video.part() == b"" and video.sent == 4
        a, b = probe(first, tmp_path), probe(second, tmp_path)
        assert int(a["video"]["nb_read_frames"]) == 51 and "audio" in a and int(b["video"]["nb_read_frames"]) == 17 and "audio" in b
    finally:
        video.close()


def test_a_part_is_handed_over_by_the_encoder_thread_so_the_run_does_not_wait_for_it():
    import threading
    from engine.models.h3 import live
    video = live.LiveVideo(24, "j")
    video.BACKLOG = 10
    gate, got = threading.Event(), []
    try:
        video.pool.submit(gate.wait)                         # the encoder is busy: a send that waited would hang here
        video.add(torch.rand(17, 16, 16, 3))
        video.send_later(lambda data, frames: got.append(frames))
        video.add(torch.rand(17, 16, 16, 3))
        video.send_later(lambda data, frames: got.append(frames))
        assert got == []                                     # both calls came back while nothing was encoded yet
        gate.set()
        video.wait()
        assert got == [17, 34]
    finally:
        gate.set()
        video.close()


def test_only_the_tail_of_the_last_chunk_can_be_in_view_in_its_place():
    done = [{"video": torch.zeros(1, 24, 10, 4, 6), "audio": torch.zeros(1, 32, 2, 57)} for _ in range(3)]
    frames = stream.chunk_frames(10)                                       # 34 pixel frames
    got = stream.history_blocks(done, 3, 2, True, frames, "none", True, tail=4)
    video = [(b["index"], b["latent"].shape[2], b.get("phase", 0)) for b in got if "latent" in b]
    assert video == [(-frames * 3, 1, 0), (-frames + stream.latent_offset(6), 4, 1)]   # the anchor, then latent frames 6-9 of the last chunk
    assert stream.latent_offset(6) == 17 + 1 and stream.latent_offset(5) == 17 and stream.latent_offset(1) == 1
    whole = stream.history_blocks(done, 3, 2, True, frames, "none", True, tail=10)        # the whole chunk or more: as without it
    plain = stream.history_blocks(done, 3, 2, True, frames, "none", True)
    assert [(b["index"], b["latent"].shape[2]) for b in whole] == [(b["index"], b["latent"].shape[2]) for b in plain]


def test_chunks_made_faster_than_they_encode_wait_instead_of_piling_up_in_memory():
    import threading
    from engine.models.h3 import live
    video = live.LiveVideo(24, "j")
    gate, added = threading.Event(), []
    try:
        video.pool.submit(gate.wait)                         # a slow encoder
        video.pending.append(video.pool.submit(lambda: None))
        video.pending.append(video.pool.submit(lambda: None))
        t = threading.Thread(target=lambda: (video.add(torch.rand(5, 16, 16, 3)), added.append(1)), daemon=True)
        t.start()
        t.join(0.5)
        assert added == []                                   # two already waiting: the third waits for room
        gate.set()
        t.join(10)
        assert added == [1]
    finally:
        gate.set()
        video.close()


def test_a_timed_prompt_no_chunk_reaches_is_said(monkeypatch):
    Ctx, pushed, saved = setup(monkeypatch, extra={"streaming": {"history": 2, "anchor": True, "every": 1, "timed": [(1.5, "b"), (1.6, "c"), (60.0, "never")]}})
    server.run(manifest(85), Ctx())
    said = [n for k, n in saved if k == "note" and "was not used" in n]
    assert len(said) == 2 and "1.5 s" in said[0] and "60 s" in said[1], said


@pytest.mark.parametrize("enabled", [False, True])
def test_scene_motion_opens_stream_and_chunk_motion_replaces_history(monkeypatch, enabled):
    Ctx, pushed, saved = setup(monkeypatch, extra={"streaming": {"motion_continuity": enabled, "sound": "all"}})
    prefix = (torch.zeros(1, 24, 5, 4, 6), torch.zeros(1, 32, 2, 28))
    overlaps = []
    base_denoise = Fake.denoise

    def denoise(self, *args, **kwargs):
        overlaps.append(kwargs.get("motion"))
        return base_denoise(self, *args, **kwargs)

    def load(ctx, model, names, media, width, height, audio_steps):
        assert enabled and (width, height, audio_steps) == (96, 64, 28)
        return prefix

    monkeypatch.setattr(Fake, "denoise", denoise)
    monkeypatch.setattr(server.motion_context, "load", load)
    request = manifest(34)
    request["inputs"]["media"] = {"motion_context": [{"sha256": "a" * 64}]}
    server.run(request, Ctx())

    assert overlaps[0] is (prefix if enabled else None)
    if enabled:
        assert overlaps[1][0].shape[2] == 5 and overlaps[1][1].shape[-1] == 28
        assert not torch.equal(overlaps[1][0], prefix[0])
    else:
        assert overlaps[1] is None
    assert [s["shapes"][0][2] for s in Fake.seen] == [10 if enabled else 5] * 2
    assert [s["shapes"][1][-1] for s in Fake.seen] == [56 if enabled else 28, 57 if enabled else 29]
    assert Fake.seen[1]["blocks"] == ([] if enabled else [(-17, 5, True)])
    assert [frames for frames, _, _ in pushed] == [17, 34]
    with wave.open(io.BytesIO(next(wav for kind, wav in saved if kind == "audio/wav"))) as audio:
        assert audio.getnframes() == (28 + 29) * 800


@pytest.mark.parametrize("chunk, older, sound", [(3, 0, "none"), (5, 0, "tail"), (10, 1, "all")])
def test_motion_between_chunks_without_previous_scene(monkeypatch, chunk, older, sound):
    cf = stream.chunk_frames(chunk)
    config = {"motion_continuity": True, "chunk": chunk, "older_count": older, "sound": sound,
              "history": 5, "anchor": True, "tail": 2}
    Ctx, pushed, saved = setup(monkeypatch, extra={"streaming": config})
    base = Fake.denoise
    previous = []

    def denoise(self, *args, **kwargs):
        overlap = kwargs.get("motion")
        if previous:
            video, audio = previous[-1]
            assert torch.equal(overlap[0], video[:, :, -5:])
            if sound == "none":
                assert overlap[1] is None
            else:
                assert torch.equal(overlap[1], audio[..., -28:])
        else:
            assert overlap is None
        v, a = base(self, *args, **kwargs)
        previous.append((v[:, :, -chunk:], a[..., -stream.audio_lengths(4, cf)[len(previous)]:]))
        return v, a

    monkeypatch.setattr(Fake, "denoise", denoise)
    server.run(manifest(4*cf), Ctx())
    assert [s["blocks"] for s in Fake.seen] == [[], [], *([[(-2*cf+17, chunk, True)]]*2 if older else [[], []])]
    assert [frames for frames, _, _ in pushed] == [cf, 2*cf, 3*cf, 4*cf]
    with wave.open(io.BytesIO(next(wav for kind, wav in saved if kind == "audio/wav"))) as audio:
        assert audio.getnframes() == sum(stream.audio_lengths(4, cf)) * 800



def test_short_motion_overlap_keeps_the_start_of_the_new_motion():
    model = types.SimpleNamespace(decode_video=lambda z, decoder: torch.arange(stream.chunk_frames(z.shape[2])))
    latents = torch.zeros(1, 24, 2, 4, 6)
    frames, length = stream.window_frames(model, latents, latents, None, 5, held_frames=5)
    assert length == 5
    assert frames.tolist() == [5, 6, 7, 8, 9]


@pytest.mark.parametrize("touched", [True, False])
def test_a_streamed_clip_keeps_its_frames_from_before_the_look_when_asked(monkeypatch, tmp_path, touched):
    Ctx, _pushed, saved = setup(monkeypatch)
    c = Ctx()
    c.stations = types.SimpleNamespace(has=lambda *names: True, busy=lambda *names: True)
    plain_join = c.join

    def join(station, values=None, **kw):
        plain_join(station, values=values, **kw)
        if station == "post" and touched:
            values.pop("keep_clean")(values["pictures"])
            values["pictures"] = values["pictures"] * 0.5
    c.join = join
    out = server.run({**manifest(40), "keep_clean": True}, c)
    assert out["video_parts"] == ["sha"] * 3 and ("clean" in out) is touched
    if touched:
        got = probe([d for k, d in saved if k == "video/mp4"][0], tmp_path)
        assert int(got["video"]["nb_read_frames"]) == 51 and "audio" in got


@pytest.mark.parametrize("start, replaced", [(0., True), (.3, True), (.5, False)])
def test_idea_setup_follows_actual_first_chunk(monkeypatch, start, replaced):
    ctx, _, _ = setup(monkeypatch)
    seen = []

    def join(self, station, values=None, **kw):
        if station == "sample":
            values["prepare_ideas"] = lambda: seen.append(values["timed_opening"])
            values["streaming"] = {"timed": [(start, "later")], "chunk": 5}

    monkeypatch.setattr(ctx, "join", join)
    server.run(manifest(34), ctx())
    assert seen == [replaced]


@pytest.mark.parametrize("motion", [False, True])
def test_stream_supplies_only_real_chunk_boundaries_and_clears_them(monkeypatch, motion):
    ctx, _, _ = setup(monkeypatch)
    seen, finished = [], []
    base = Fake.denoise

    def join(self, station, values=None, **kw):
        if station == "sample":
            self.values = values
            values["streaming"] = {"motion_continuity": motion}
            values["finish_persistence"] = lambda: finished.append("stream_chunk" not in values)

    instance = ctx()

    def denoise(self, *args, **kw):
        seen.append(instance.values["stream_chunk"])
        return base(self, *args, **kw)

    monkeypatch.setattr(ctx, "join", join)
    monkeypatch.setattr(Fake, "denoise", denoise)
    server.run(manifest(51), instance)
    assert seen == [(0, 0, 5), (1, 5 if motion else 0, 5), (2, 5 if motion else 0, 5)]
    assert finished == [True] and "finish_persistence" not in instance.values


def test_steps_per_chunk_leaves_the_levels_of_a_few_step_adapter_alone():
    from backend.hooks import RunHooks
    from backend.modules import ModuleRun
    from engine.modules.streaming import server as streaming
    levels = torch.tensor([1.0, 0.968, 0.9, 0.667, 0.0])
    for few, expected in ((False, 3), (True, 5)):
        hooks = RunHooks()
        run = ModuleRun("streaming", {"enabled": True, "steps": 2}, hooks, None)
        if few:
            run.values["few_step"] = True
        streaming.sample(run)
        assert len(hooks.schedule(levels)) == expected
        assert any("Steps per chunk (2) is not used" in n for n in run.notes) is few


def test_a_first_chunk_that_is_cut_away_whole_leaves_the_rest_of_the_clip(monkeypatch, tmp_path):
    from engine.modules.cut_opening import server as cutting
    Ctx, pushed, saved = setup(monkeypatch)
    c = Ctx()
    c.stations = types.SimpleNamespace(has=lambda *names: True, busy=lambda *names: True)
    plain_join = c.join

    def join(station, values=None, **kw):
        plain_join(station, values=values, **kw)
        if station == "post":
            cutting.post(types.SimpleNamespace(settings={"frames": 20}, values=values, note=lambda text: None))
    c.join = join
    server.run(manifest(40), c)
    got = joined([p for p in pushed if p[2]], tmp_path)
    assert int(got["video"]["nb_read_frames"]) == 31


def test_the_bar_counts_the_steps_that_really_run(monkeypatch):
    Ctx, pushed, saved = setup(monkeypatch)
    c, bar = Ctx(), []
    c.progress = lambda d, t, stage="sample": bar.append((d, t))
    plain = Fake.denoise

    def staged(self, cond, shapes, seed, sigmas, stepper, hooks, device, state=None, **kw):
        state.steps = 5                                         # Two stages runs steps of its own, whatever the schedule holds
        for i in range(5):
            for hook in hooks["step_after"]:
                hook(i, torch.zeros(1), torch.zeros(1))
        return plain(self, cond, shapes, seed, sigmas, stepper, hooks, device, state=state, **kw)
    monkeypatch.setattr(Fake, "denoise", staged)
    server.run(manifest(40), c)
    assert [b for b in bar if b[1] == 15] == [(i + 1, 15) for i in range(15)]


def test_with_two_stages_the_log_says_that_steps_per_chunk_is_not_used():
    from backend.hooks import RunHooks
    from backend.modules import ModuleRun
    from engine.modules.streaming import server as streaming
    for stages, said in ((None, "at most 2 steps per chunk"), (types.SimpleNamespace(c2s=False, steppe=None, steps=2, refine=3), "Steps per chunk (2) only counts for a chunk too small"),
                         (types.SimpleNamespace(c2s=True, steppe=None), "at most 2 steps per chunk")):
        hooks = RunHooks()
        run = ModuleRun("streaming", {"enabled": True, "steps": 2}, hooks, None)
        streaming.sample(run)
        run.values["stages"] = stages
        hooks.schedule(torch.linspace(1, 0, 9))
        assert any(said in n for n in run.notes), run.notes


def test_every_chunk_tells_the_modules_the_words_it_is_sampled_with(monkeypatch):
    Ctx, pushed, saved = setup(monkeypatch, extra={"streaming": {"history": 2, "timed": [(0.8, "a lake")]}})
    monkeypatch.setattr(Fake, "encode", lambda self, prompt, *a, **k: types.SimpleNamespace(embeds=torch.full((1, 3, 2), float(len(prompt))), token_tags=None))
    seen, plain, c = [], Fake.denoise, Ctx()
    values = {}
    plain_join = c.join

    def join(station, values=None, **kw):
        plain_join(station, values=values, **kw)
        if station == "sample":
            c.values = values
    c.join = join
    monkeypatch.setattr(Fake, "denoise", lambda self, *a, **k: (seen.append(None if c.values.get("chunk_prompt") is None else float(c.values["chunk_prompt"][0, 0, 0])), plain(self, *a, **k))[1])
    server.run(manifest(40), c)
    assert seen == [None, 6.0, 6.0]


PINS = [{"index": 0, "latent": torch.zeros(1, 24, 1, 4, 6)}, {"index": 39, "latent": torch.ones(1, 24, 1, 4, 6)}]


def test_a_start_picture_opens_the_first_chunk_and_an_end_picture_closes_the_last():
    where = lambda i, n, before=0: [k["index"] for k in stream.pinned_here(PINS, i, n, 17, before)]      # noqa: E731
    assert [where(i, 3) for i in range(3)] == [[0], [], [16]]
    assert [where(i, 3, 17) for i in range(3)] == [[17], [], [33]]         # overlap frames laid in front of the chunk
    assert where(0, 1) == [0, 16]


@pytest.mark.parametrize("config, wanted", [
    ({"history": 1, "anchor": False}, [[0], [-17], [16, -17]]),
    ({"motion_continuity": True}, [[0], [], [33]]),
    ({"history": 1, "anchor": False, "cache": "on"}, [[0], [], [16]])])
def test_the_end_picture_reaches_the_model_in_the_last_chunk(monkeypatch, config, wanted):
    from engine.models.h3.spark.cache import HistoryCache
    Ctx, pushed, saved = setup(monkeypatch, extra={"streaming": {**config, **({"cache": HistoryCache()} if "cache" in config else {})}})
    seen = []
    plain = Fake.denoise

    def denoise(self, cond, shapes, seed, sigmas, stepper, hooks, device, keyframes=None, **kw):
        cache = config.get("cache") and Ctx.cached
        if cache and cache.capturing:
            cache.blocks[0] = (torch.zeros(1), torch.zeros(1))
        else:
            seen.append([k["index"] for k in keyframes or []])
        return plain(self, cond, shapes, seed, sigmas, stepper, hooks, device, keyframes=keyframes, **kw)
    monkeypatch.setattr(Fake, "denoise", denoise)
    monkeypatch.setattr(Fake, "encode_picture", lambda self, image, device: torch.zeros(1, 24, 1, 4, 6), raising=False)
    monkeypatch.setattr(server, "_pictures", lambda *a: [{"index": 0, "image": None}, {"index": -1, "image": None}])
    real = stream.run

    def run(env):
        Ctx.cached = env.config.get("cache")
        return real(env)
    monkeypatch.setattr(stream, "run", run)
    server.run(manifest(40), Ctx())
    assert seen == wanted


def test_an_adapter_that_writes_the_pictures_itself_gives_each_chunk_its_own(monkeypatch):
    Ctx, pushed, saved = setup(monkeypatch)
    c, shown = Ctx(), []
    c.hooks.state.dwd = True
    plain = Fake.denoise

    def denoise(self, *a, state=None, **kw):
        assert state.pixels is None, "a chunk must not be shown with the pictures of the one before"
        state.pixels = torch.full((17, 32, 48, 3), 0.1 * (1 + len(Fake.seen)))
        return plain(self, *a, state=state, **kw)

    def decode_video(self, z, decoder=None, pixels=None):
        assert pixels is not None, "the video VAE has nothing to do here"
        shown.append(round(float(pixels.mean()), 1))
        return pixels
    monkeypatch.setattr(Fake, "denoise", denoise)
    monkeypatch.setattr(Fake, "decode_video", decode_video)
    server.run(manifest(40), c)
    assert shown == [0.1, 0.2, 0.3]

    monkeypatch.setattr(Fake, "denoise", plain)
    c.hooks.state.pixels = None
    with pytest.raises(ValueError, match="never reached"):
        server.run(manifest(40), c)


def test_rereading_a_finished_chunk_writes_no_pictures():
    state = types.SimpleNamespace(dwd=True)
    with stream._only_reading(state):
        assert state.dwd is False and state.reading is True
    assert state.dwd is True and state.reading is False


def test_steps_per_chunk_waits_for_a_clip_that_two_stages_does_not_split():
    from backend.hooks import RunHooks
    from backend.modules import ModuleRun
    from engine.modules.streaming import server as streaming
    hooks, stages = RunHooks(), types.SimpleNamespace(c2s=False, steppe=None, steps=2, refine=3)
    run = ModuleRun("streaming", {"enabled": True, "steps": 2}, hooks, None)
    streaming.sample(run)
    run.values["stages"] = stages
    levels = torch.linspace(1, 0, 9)
    assert hooks.schedule(levels) is levels, "the levels Two stages cuts are the ones it was set for"
    assert not any("at most" in n for n in run.notes)
    assert len(stages.unsplit(levels)) == 3 and any("at most 2 steps per chunk" in n for n in run.notes)
    before = list(run.notes)
    hooks.schedule(levels), stages.unsplit(levels)
    assert run.notes == before, "the next chunk says nothing twice"


def test_more_steps_per_chunk_than_the_run_has_are_named():
    from backend.hooks import RunHooks
    from backend.modules import ModuleRun
    from engine.modules.streaming import server as streaming
    for steps, levels, said in ((60, 6, True), (5, 6, False), (3, 6, False)):
        hooks = RunHooks()
        run = ModuleRun("streaming", {"enabled": True, "steps": steps}, hooks, None)
        streaming.sample(run)
        hooks.schedule(torch.linspace(1, 0, levels))
        assert any("the run has 5 steps" in n for n in run.notes) is said


def test_the_log_names_what_a_chunk_really_reads():
    from backend.hooks import RunHooks
    from backend.modules import ModuleRun
    from engine.modules.streaming import server as streaming

    def view(**s):
        run = ModuleRun("streaming", {"enabled": True, **s}, RunHooks(), None)
        streaming.sample(run)
        return run.values["streaming"], next(n for n in run.notes if "in view" in n)
    whole = {"mode": "plain", "motion_continuity": False}
    for settings in (whole, {**whole, "anchor": False}, {**whole, "tail": 1}, {"mode": "plain"}):
        cfg, said = view(**settings)
        if settings.get("motion_continuity", True):
            continue
        assert ("first frame kept" in said) == bool(cfg["anchor"]), (settings, said)
        assert ("latent frame(s) of the chunk before" in said) == (0 < cfg["tail"] < cfg["chunk"]), (settings, said)


def test_a_streamed_video_with_nothing_to_finish_still_asks_for_the_cards_encoder(monkeypatch):
    asked = []
    monkeypatch.setattr(live.LiveVideo, "encode_as", lambda self, encode, note=None: asked.append((dict(encode), note is not None)))
    Ctx, _pushed, _saved = setup(monkeypatch)
    server.run(manifest(40), Ctx())
    assert asked == [({"encoder": "auto"}, True)]
