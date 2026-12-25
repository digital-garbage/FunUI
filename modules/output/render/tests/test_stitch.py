"""The final cut. The filter graph is checked as text; the render and export are run on real ffmpeg."""

import os
import re
import subprocess

import pytest

from modules.output.render.tests.clips import comfy, heard, make_clip, make_sound_window, needs_ffmpeg, probe  # noqa: F401
from core import projects
from modules.output.render import files, overlays, stitch


def clip(name, dur=2.0, **extra):
    return {"filename": name, "subfolder": "", "type": "output", "in": 0, "dur": dur,
            "fx": {}, "fps": 25, "w": 160, "h": 120, "transition": "", "tdur": 0, "volume": 1.0, **extra}


# --- the graph, as text ---------------------------------------------------------


def test_a_crossfade_overlaps_and_a_hard_cut_concatenates():
    a = clip("a.mp4", transition="crossfade", tdur=0.5)
    g, audio = stitch.build_filter([a, clip("b.mp4"), clip("c.mp4")])
    assert audio and "xfade=transition=fade:duration=0.480000:offset=1.510000" in g
    assert "acrossfade=d=0.500" in g
    assert "[vx1][v2]concat=n=2:v=1:a=0[vc2]" in g.replace("[v2]", "[v2]")


def test_a_seam_longer_than_a_clip_is_a_hard_cut_not_a_broken_graph():
    g, _ = stitch.build_filter([clip("a.mp4", transition="crossfade", tdur=5.0), clip("b.mp4")])
    assert "xfade" not in g and "concat=n=2:v=1:a=0[vc1]" in g


def test_a_gap_adds_black_and_silence_of_that_length():
    g, _ = stitch.build_filter([clip("a.mp4", gap_after=0.75), clip("b.mp4")])
    assert "color=c=black:s=160x120:r=25:d=0.760" in g and "anullsrc=r=48000:cl=stereo:d=0.750" in g


def test_a_clip_with_no_sound_contributes_silence_instead_of_sinking_the_render():
    g, _ = stitch.build_filter([clip("a.mp4", has_audio=False), clip("b.mp4")])
    assert "[0:a:0]" not in g and "anullsrc=r=48000:cl=stereo:d=2.000" in g and "[1:a:0]" in g


def test_audio_is_resampled_so_clips_of_different_rates_can_be_joined():
    g, _ = stitch.build_filter([clip("a.mp4"), clip("b.mp4")])
    assert g.count("sample_rates=48000") >= 2


def test_reversed_clip_reverses_its_sound_too_and_volume_applies():
    g, _ = stitch.build_filter([clip("a.mp4", fx={"reverse": True}, volume=0.5)])
    assert "areverse,asetpts=N/SR/TB,volume=0.500" in g


@needs_ffmpeg
def test_a_sound_that_starts_late_stays_with_its_picture(comfy):
    make_sound_window(comfy.output / "late.mp4", 1.0, 3.0)
    make_sound_window(comfy.output / "early.mp4", 0.0, 1.0)
    out = stitch.render(projects.Project(width=160, height=120),
                        [clip("late.mp4", dur=3.0), clip("early.mp4", dur=3.0), clip("late.mp4", dur=3.0, fx={"reverse": True}), clip("early.mp4", dur=3.0, fx={"reverse": True})])
    want = [(1.0, 4.0), (6.0, 8.0), (11.0, 12.0)]
    got = heard(comfy.temp / out["media"]["filename"])
    assert len(got) == 3 and all(a == pytest.approx(b, abs=0.12) for x, y in zip(got, want) for a, b in zip(x, y)), got


@needs_ffmpeg
def test_a_window_cut_past_the_end_of_the_sound_renders_silent(comfy):
    make_sound_window(comfy.output / "early.mp4", 0.0, 1.0)
    out = stitch.render(projects.Project(width=160, height=120), [clip("early.mp4", **{"in": 1.6}, dur=1.2), clip("early.mp4", dur=2.0)])
    [(a, b)] = heard(comfy.temp / out["media"]["filename"])
    assert (a, b) == (pytest.approx(1.2, abs=0.12), pytest.approx(2.2, abs=0.12))


def test_what_ffmpeg_says_is_the_reason_and_not_its_statistics(tmp_path):
    with pytest.raises(files.ClipError) as got:
        files.run([files.ffmpeg(), "-y", "-i", str(tmp_path / "gone.mp4"), str(tmp_path / "out.mp4")])
    assert "No such file" in str(got.value) and "configuration:" not in str(got.value)


def test_keep_original_off_drops_the_clips_sound_and_extra_tracks_still_mix():
    g, has_audio = stitch.build_filter([clip("a.mp4")], keep_original=False)
    assert not has_audio and "[a0]" not in g
    g, has_audio = stitch.build_filter([clip("a.mp4")], [{"start_sec": 1.5, "volume": 0.5}],
                                       keep_original=False, base_input=1)
    assert has_audio and "[1:a:0]" in g and "adelay=1500|1500" in g and "volume=0.500" in g


def test_a_reverse_that_cannot_run_names_the_clip():
    with pytest.raises(stitch.RenderError, match="Clip 2: Reverse needs every frame"):
        stitch.build_filter([clip("a.mp4"), clip("b.mp4", dur=90.0, fx={"reverse": True})])


def test_no_clips_and_no_canvas_is_refused():
    with pytest.raises(stitch.RenderError, match="nothing to render"):
        stitch.build_filter([])


def test_junk_clip_numbers_do_not_crash_the_graph():
    g, _ = stitch.build_filter([clip("a.mp4", dur="x", tdur=float("nan"), volume=None, w="wide", fps=None)])
    assert "[0:v:0]" in g


def _levels(path, spans):
    """How loud the sound is in each (start, length) stretch: ffmpeg's mean volume, in dB."""
    out = []
    for start, long in spans:
        said = subprocess.run(["ffmpeg", "-hide_banner", "-ss", str(start), "-t", str(long), "-i", str(path), "-vn", "-af", "volumedetect", "-f", "null", "-"],
                              capture_output=True, text=True, check=True).stderr
        out.append(float(re.search(r"mean_volume: (-?[\d.]+) dB", said).group(1)))
    return out


@needs_ffmpeg
def test_an_audio_lane_fades_in_and_out_and_fades_out_where_the_video_ends(comfy, monkeypatch):
    from core import media
    wav = comfy.root / "tone.wav"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=duration=10", str(wav)], check=True, capture_output=True)
    monkeypatch.setattr(media, "path_for", lambda ref: wav)
    monkeypatch.setattr(media, "is_id", lambda ref: True)
    make_clip(comfy.output / "mute.mp4", 4.0, audio=False)
    lane = {"id": "t", "media_ref": "aaaaaaaaaaaa", "start_sec": 0, "fade_in_sec": 1.5, "fade_out_sec": 1.5}
    for extra in ({}, {"source_in_sec": 0, "source_dur": 10.0}):          # with and without a recorded length: the sound is longer than the video
        out = stitch.render(projects.Project(width=160, height=120, audio_tracks=[{**lane, **extra}]), [clip("mute.mp4", dur=4.0)])
        first, middle, last = _levels(comfy.temp / out["media"]["filename"], [(0, 0.3), (1.8, 0.4), (3.7, 0.3)])
        assert first < middle - 10 and last < middle - 10, (first, middle, last)
    plain = stitch.render(projects.Project(width=160, height=120, audio_tracks=[{**lane, "fade_in_sec": 0, "fade_out_sec": "junk"}]), [clip("mute.mp4", dur=4.0)])
    first, middle, last = _levels(comfy.temp / plain["media"]["filename"], [(0, 0.3), (1.8, 0.4), (3.7, 0.3)])
    assert abs(first - middle) < 2 and abs(last - middle) < 2
    short = {**lane, "source_in_sec": 0, "source_dur": 2.0, "fade_in_sec": 0, "fade_out_sec": 30.0}          # longer than the sound: the whole of it falls
    graph, _ = stitch.build_filter([clip("a.mp4", dur=4.0)], [{**short, "fade_out": 30.0, "start_sec": 1.0}], base_input=1)
    assert "afade=t=out:st=0.000:d=2.000,adelay=1000|1000" in graph


# --- overlays ---------------------------------------------------------------------


def test_each_overlay_reads_its_own_picture_even_when_an_earlier_one_is_not_drawn():
    ovs = [{"kind": "image", "duration_sec": 0}, {"kind": "image", "duration_sec": 2, "start_sec": 1, "x": 0.25}]
    lines, final = overlays.composite("[vbase]", ovs, canvas_w=160, image_labels=["[5:v:0]", "[6:v:0]"])
    assert final == "[vov1]" and "[6:v:0]scale=" in lines[0] and "[5:v:0]" not in "".join(lines)
    assert "enable='gte(t,0.999000)*lt(t,2.999000)'" in lines[-1] and "overlay=x=0.250000*W-w/2" in lines[-1]


def test_overlays_stack_by_lane_then_start():
    lanes = [{"id": "low"}, {"id": "high"}]
    ovs = [{"id": 1, "lane_id": "high", "start_sec": 0}, {"id": 2, "lane_id": "low", "start_sec": 5},
           {"id": 3, "lane_id": "low", "start_sec": 1}]
    assert [o["id"] for o in overlays.in_stacking_order(ovs, lanes)] == [3, 2, 1]


# --- real ffmpeg ------------------------------------------------------------------


@needs_ffmpeg
def test_two_clips_with_a_crossfade_and_effects_render_to_the_right_length_and_size(comfy):
    make_clip(comfy.output / "a.mp4", 2.0, size="160x120")
    make_clip(comfy.output / "b.mp4", 2.0, size="320x180")           # a different native size
    proj = projects.Project(width=160, height=120, frame_rate=25)
    out = stitch.render(proj, [clip("a.mp4", transition="crossfade", tdur=0.5, fx={"flip_h": True, "blur": 0.1}),
                               clip("b.mp4", fx={"fit": "fill", "fade_out": 0.3})])
    assert out["clips"] == 2 and out["media"]["type"] == "temp"
    dur, w, h, audio = probe(comfy.temp / out["media"]["filename"])
    assert (w, h) == (160, 120) and audio
    assert dur == pytest.approx(3.5, abs=0.15)                       # 2 + 2 - the 0.5 s overlap


@needs_ffmpeg
def test_a_silent_clip_among_clips_with_sound_still_renders(comfy):
    make_clip(comfy.output / "a.mp4", 1.0, audio=False)
    make_clip(comfy.output / "b.mp4", 1.0)
    out = stitch.render(projects.Project(width=160, height=120), [clip("a.mp4", dur=1.0), clip("b.mp4", dur=1.0)])
    dur, _w, _h, audio = probe(comfy.temp / out["media"]["filename"])
    assert audio and dur == pytest.approx(2.0, abs=0.15)


@needs_ffmpeg
def test_a_trim_window_and_a_gap_are_honoured(comfy):
    make_clip(comfy.output / "a.mp4", 4.0)
    out = stitch.render(projects.Project(width=160, height=120),
                        [clip("a.mp4", dur=1.0, **{"in": 1.5}, gap_after=0.5), clip("a.mp4", dur=1.0)])
    dur, *_ = probe(comfy.temp / out["media"]["filename"])
    assert dur == pytest.approx(2.5, abs=0.15)


@needs_ffmpeg
def test_a_reversed_clip_renders(comfy):
    make_clip(comfy.output / "a.mp4", 1.0)
    out = stitch.render(projects.Project(width=160, height=120), [clip("a.mp4", dur=1.0, fx={"reverse": True})])
    assert probe(comfy.temp / out["media"]["filename"])[0] == pytest.approx(1.0, abs=0.15)


@needs_ffmpeg
def test_overlays_and_audio_lanes_render_with_no_clips_at_all(comfy):
    from core import media
    wav = comfy.root / "tone.wav"
    import subprocess
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=330:duration=2", str(wav)],
                   check=True, capture_output=True)
    entry = media.save_upload("tone.wav", wav.read_bytes())
    proj = projects.Project(width=160, height=120, frame_rate=25, audio_tracks=[
        {"id": "a1", "kind": "overlay", "media_ref": entry["id"], "start_sec": 0.5, "volume": 1.0,
         "source_in_sec": 0, "source_dur": 1.5}],
        overlay_lanes=[{"id": "l1"}],
        overlay_tracks=[{"id": "t1", "lane_id": "l1", "kind": "text", "text": "hello", "start_sec": 0,
                         "duration_sec": 1.5, "x": 0.5, "y": 0.5, "font_size": 24, "color": "#ffcc00",
                         "bold": True, "italic": True, "shadow": True, "bg_enabled": True}])
    out = stitch.render(proj, [])
    dur, w, h, audio = probe(comfy.temp / out["media"]["filename"])
    assert (w, h) == (160, 120) and audio and dur == pytest.approx(2.0, abs=0.2)


@needs_ffmpeg
def test_nothing_to_render_says_so(comfy):
    with pytest.raises(stitch.RenderError, match="Nothing to render"):
        stitch.render(projects.Project(), [])


@needs_ffmpeg
def test_a_missing_clip_file_is_a_sentence_not_a_traceback(comfy):
    with pytest.raises(stitch.RenderError, match="not on disk"):
        stitch.render(projects.Project(), [clip("gone.mp4")])


@needs_ffmpeg
def test_a_damaged_clip_is_named(comfy):
    make_clip(comfy.output / "good.mp4", 1.0)
    (comfy.output / "hurt.mp4").write_bytes(b"\0" * 500)
    with pytest.raises(stitch.RenderError, match="hurt.mp4 cannot be read"):
        stitch.render(projects.Project(), [clip("good.mp4", dur=1.0), clip("hurt.mp4", dur=1.0)])


@needs_ffmpeg
def test_a_clip_that_was_cut_off_keeps_its_length_so_the_ones_after_it_stay_in_place(comfy):
    for name in ("hurt.mp4", "good.mp4"):
        make_clip(comfy.output / name, 2.0)
    whole = (comfy.output / "hurt.mp4").read_bytes()
    (comfy.output / "hurt.mp4").write_bytes(whole[:len(whole) * 6 // 10])
    out = stitch.render(projects.Project(), [clip("hurt.mp4", dur=2.0), clip("good.mp4", dur=2.0)])
    assert probe(comfy.temp / out["media"]["filename"])[0] == pytest.approx(4.0, abs=0.15)


@needs_ffmpeg
def test_a_clip_name_that_climbs_out_of_the_output_folder_is_not_found(comfy):
    (comfy.root / "secret.mp4").write_bytes(b"x")
    with pytest.raises(stitch.RenderError):
        stitch.render(projects.Project(), [{**clip("secret.mp4"), "subfolder": ".."}])


@needs_ffmpeg
def test_export_one_clip_trims_and_several_hard_cut(comfy):
    make_clip(comfy.output / "a.mp4", 3.0)
    one = stitch.concat([{"filename": "a.mp4", "in": 1.0, "dur": 1.0}])
    assert probe(comfy.temp / one["media"]["filename"])[0] == pytest.approx(1.0, abs=0.15)
    two = stitch.concat([{"filename": "a.mp4", "in": 0, "dur": 1.0}, {"filename": "a.mp4", "in": 1.0, "dur": 1.0}])
    assert two["clips"] == 2 and probe(comfy.temp / two["media"]["filename"])[0] == pytest.approx(2.0, abs=0.2)
    assert not [p for p in os.listdir(comfy.temp) if p.startswith(("funui_seg_", "funui_concat_"))]
    with pytest.raises(stitch.RenderError):
        stitch.concat([])


def test_the_picture_never_drifts_from_the_sound_over_many_clips():
    clips = [clip(f"{i}.mp4", dur=4.3, gap_after=0.31 if i % 9 == 0 else 0, **({"transition": "crossfade", "tdur": 0.5} if i % 7 == 0 else {})) for i in range(60)]
    g, _ = stitch.build_filter(clips)
    frames = sum(int(n) for n in re.findall(r"trim=end_frame=(\d+)", g)) + sum(round(float(d) * 25) for d in re.findall(r"color=c=black[^;]*?:d=([\d.]+)", g))
    nominal = 60 * 4.3 + 0.31 * sum(i % 9 == 0 for i in range(59))
    assert frames / 25 == pytest.approx(nominal, abs=0.4)            # crossfades start between frames; was 1.2 s


@needs_ffmpeg
def test_a_long_filter_graph_reaches_ffmpeg_through_a_file(comfy, monkeypatch):
    monkeypatch.setattr(files, "LONG_GRAPH", 10)
    make_clip(comfy.output / "a.mp4", 2.0)
    two = [{"filename": "a.mp4", "in": 0, "dur": 1.0}, {"filename": "a.mp4", "in": 1.0, "dur": 1.0}]
    out = stitch.concat(two)
    assert probe(comfy.temp / out["media"]["filename"])[0] == pytest.approx(2.0, abs=0.1)
    out = stitch.render(projects.Project(width=160, height=120), [clip("a.mp4", dur=1.0), clip("a.mp4", dur=1.0)])
    assert probe(comfy.temp / out["media"]["filename"])[0] == pytest.approx(2.0, abs=0.1)


@pytest.mark.parametrize("said, option", [("ffmpeg version 6.1.1-3ubuntu5", "-filter_complex_script"), ("ffmpeg version n7.1", "-/filter_complex"),
                                          ("ffmpeg version 8.0", "-/filter_complex"), ("ffmpeg version N-118000-g1", "-/filter_complex")])
def test_the_graph_file_option_follows_the_ffmpeg_version(monkeypatch, said, option):
    monkeypatch.setattr(files, "ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(files.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": said})())
    assert files._graph_file_option() == option


@needs_ffmpeg
def test_a_clip_of_an_odd_size_can_be_cut(comfy):
    src, out = comfy.output / "odd.mp4", comfy.temp / "cut.mp4"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=s=161x121:d=1", "-c:v", "mpeg4", str(src)], capture_output=True, check=True)
    files.trim(str(src), str(out), 0, 0.5)
    assert files.dimensions(str(out)) == (160, 120)


@needs_ffmpeg
def test_a_separated_audio_lane_plays_the_clips_own_sound_from_its_file(comfy):
    make_clip(comfy.output / "a.mp4", 2.0)
    proj = projects.Project(width=160, height=120, audio_tracks=[
        {"id": "s", "kind": "separated", "scene_id": "sc1", "start_sec": 0}])
    out = stitch.render(proj, [clip("a.mp4", dur=2.0, scene_id="sc1", volume=0)])          # the clip itself is silent: only its lane is heard
    assert probe(comfy.temp / out["media"]["filename"])[3] is True


@needs_ffmpeg
@pytest.mark.parametrize("keep_picture", [False, True])
def test_detached_sound_renders_after_deleting_or_shortening_its_video(comfy, keep_picture):
    make_clip(comfy.output / "source.mp4", 2.0)
    make_clip(comfy.output / "other.mp4", 1.0, audio=False)
    proj = projects.Project(width=160, height=120, audio_tracks=[{
        "id": "track", "kind": "detached", "start_sec": 0.5,
        "pinned_media": {"filename": "source.mp4", "type": "output"},
        "source_in_sec": 0.3, "source_dur": 1.5,
    }])
    clips = [clip("other.mp4", dur=1, scene_id="new")] if keep_picture else []
    out = stitch.render(proj, clips)
    path = comfy.temp / out["media"]["filename"]
    assert not out["warnings"]
    assert _video_seconds(path) == pytest.approx(2, abs=0.1)
    assert _audio_seconds(path) == pytest.approx(2, abs=0.1)


def _streams(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path)], check=True, capture_output=True, text=True).stdout
    return out.split()


@needs_ffmpeg
def test_only_the_sound_is_the_sound_of_the_render_without_a_picture(comfy):
    """Seams, gaps, volumes and lanes as in the video: the two sound tracks run equally long, and overlays are not drawn."""
    make_clip(comfy.output / "a.mp4", 2.0)
    make_clip(comfy.output / "b.mp4", 2.0, audio=False)
    proj = projects.Project(width=160, height=120, overlay_tracks=[{"id": "o", "kind": "text", "text": "x", "start_sec": 0, "duration_sec": 1}],
                            audio_tracks=[{"id": "t", "kind": "detached", "start_sec": 3.0, "pinned_media": {"filename": "a.mp4", "type": "output"}, "source_dur": 2.0}])
    cut = lambda: [clip("a.mp4", dur=2.0, transition="crossfade", tdur=0.5), clip("b.mp4", dur=2.0, gap_after=0.4), clip("a.mp4", dur=1.0, volume=0.5)]      # noqa: E731
    video, sound = stitch.render(proj, cut()), stitch.render(proj, cut(), sound_only=True)
    path = comfy.temp / sound["media"]["filename"]
    assert path.suffix == ".m4a" and sound["media"]["kind"] == "audio" and _streams(path) == ["audio"] and not sound["warnings"]
    assert _audio_seconds(path) == pytest.approx(_audio_seconds(comfy.temp / video["media"]["filename"]), abs=0.05)


@needs_ffmpeg
def test_only_the_sound_works_without_clips_and_says_when_there_is_none(comfy):
    make_clip(comfy.output / "a.mp4", 2.0)
    make_clip(comfy.output / "mute.mp4", 1.0, audio=False)
    lane = {"id": "t", "kind": "detached", "start_sec": 0.5, "pinned_media": {"filename": "a.mp4", "type": "output"}, "source_dur": 1.5}
    out = stitch.render(projects.Project(audio_tracks=[lane]), [], sound_only=True)
    assert _streams(comfy.temp / out["media"]["filename"]) == ["audio"]
    for clips in ([clip("mute.mp4", dur=1.0)], [clip("a.mp4", dur=2.0, volume=0)]):
        with pytest.raises(stitch.RenderError, match="no sound"):
            stitch.render(projects.Project(), clips, sound_only=True)


@needs_ffmpeg
def test_a_missing_detached_source_cannot_export_silent_blank_video(comfy):
    proj = projects.Project(audio_tracks=[{"id": "track", "kind": "detached", "start_sec": 1,
        "pinned_media": {"filename": "gone.mp4", "type": "temp"}, "source_dur": 2}])
    with pytest.raises(stitch.RenderError, match="source files are missing"):
        stitch.render(proj, [])


@needs_ffmpeg
def test_export_keeps_the_sound_when_the_first_clip_is_silent(comfy):
    make_clip(comfy.output / "quiet.mp4", 1.0, audio=False)
    make_clip(comfy.output / "loud.mp4", 1.0, audio=True)
    out = stitch.concat([{"filename": "quiet.mp4", "dur": 1.0}, {"filename": "loud.mp4", "dur": 1.0}])
    assert files.has_audio(str(comfy.temp / out["media"]["filename"]))


@needs_ffmpeg
def test_export_of_a_window_past_the_end_says_so_and_leaves_nothing(comfy):
    make_clip(comfy.output / "a.mp4", 1.0)
    with pytest.raises(stitch.RenderError, match="shorter than the window|past"):
        stitch.concat([{"filename": "a.mp4", "in": 5, "dur": 1.0}])
    with pytest.raises(stitch.RenderError, match="Clip 1"):
        stitch.concat([{"filename": "a.mp4", "in": 0, "dur": 3.0}])
    with pytest.raises(stitch.RenderError, match="Scene 4 has"):              # the scenes before it have nothing to render: the app says which one this is
        stitch.concat([{"filename": "a.mp4", "in": 0, "dur": 3.0, "scene_no": 4}])
    assert not os.listdir(comfy.temp)


@needs_ffmpeg
def test_two_exports_in_one_second_do_not_share_a_file(comfy):
    make_clip(comfy.output / "a.mp4", 1.0)
    first = stitch.concat([{"filename": "a.mp4", "dur": 1.0}])["media"]["filename"]
    second = stitch.concat([{"filename": "a.mp4", "dur": 1.0}])["media"]["filename"]
    assert first != second and (comfy.temp / first).is_file() and (comfy.temp / second).is_file()


def _audio_seconds(path):
    import subprocess
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                          "stream=duration", "-of", "default=nw=1:nk=1", str(path)],
                         capture_output=True, text=True).stdout.split()
    return float(out[0])


@needs_ffmpeg
def test_a_clip_whose_sound_is_shorter_than_its_picture_does_not_pull_later_sound_early(comfy):
    import subprocess
    short = comfy.output / "short.mp4"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=duration=2:size=160x120:rate=25",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=1.5", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", str(short)], check=True, capture_output=True)
    out = stitch.render(projects.Project(width=160, height=120),
                        [clip("short.mp4", dur=2.0), clip("short.mp4", dur=2.0), clip("short.mp4", dur=2.0)])
    assert _audio_seconds(comfy.temp / out["media"]["filename"]) == pytest.approx(6.0, abs=0.15)


@needs_ffmpeg
def test_an_odd_canvas_renders(comfy):
    make_clip(comfy.output / "a.mp4", 1.0, size="160x120")
    out = stitch.render(projects.Project(width=161, height=121), [clip("a.mp4", dur=1.0, w=161, h=121)])
    assert probe(comfy.temp / out["media"]["filename"])[1:3] == (160, 120)


@needs_ffmpeg
def test_export_of_clips_with_different_frame_rates_keeps_picture_and_sound_together(comfy):
    make_clip(comfy.output / "a.mp4", 2.0, rate=25)
    make_clip(comfy.output / "b.mp4", 2.0, rate=30)
    out = stitch.concat([{"filename": "a.mp4", "dur": 2.0}, {"filename": "b.mp4", "dur": 2.0}])
    path = comfy.temp / out["media"]["filename"]
    assert probe(path)[0] == pytest.approx(4.0, abs=0.25)
    assert _audio_seconds(path) == pytest.approx(4.0, abs=0.25)


@needs_ffmpeg
def test_a_render_says_what_it_left_out(comfy):
    make_clip(comfy.output / "a.mp4", 1.0)
    proj = projects.Project(width=160, height=120,
                            overlay_tracks=[{"id": "o1", "kind": "image", "media_ref": "aaaaaaaaaaaa",
                                             "start_sec": 0, "duration_sec": 1}],
                            audio_tracks=[{"id": "t1", "media_ref": "bbbbbbbbbbbb", "start_sec": 0}])
    out = stitch.render(proj, [clip("a.mp4", dur=1.0)])
    assert len(out["warnings"]) == 2 and "overlay" in out["warnings"][0] and "audio" in out["warnings"][1]


@needs_ffmpeg
def test_a_crossfade_after_a_hard_cut_or_a_gap_renders(comfy):
    make_clip(comfy.output / "a.mp4", 2.0, size="160x120")
    c = lambda **k: clip("a.mp4", dur=2.0, **k)            # noqa: E731
    for first in ({}, {"gap_after": 0.5}):
        out = stitch.render(projects.Project(width=160, height=120),
                            [c(**first), c(transition="crossfade", tdur=0.5), c()])
        assert probe(comfy.temp / out["media"]["filename"])[0] > 5.0


@needs_ffmpeg
def test_a_clip_whose_render_is_shorter_than_its_window_is_refused(comfy):
    make_clip(comfy.output / "a.mp4", 1.0)
    with pytest.raises(stitch.RenderError, match="Clip 1 has"):
        stitch.render(projects.Project(width=160, height=120), [clip("a.mp4", dur=2.0)])


@needs_ffmpeg
def test_an_audio_lane_with_no_recorded_length_renders_as_long_as_its_file(comfy, monkeypatch):
    import subprocess
    from core import media
    wav = comfy.root / "song.wav"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=duration=3", str(wav)], check=True, capture_output=True)
    monkeypatch.setattr(media, "path_for", lambda ref: wav)
    monkeypatch.setattr(media, "is_id", lambda ref: True)
    proj = projects.Project(width=160, height=120, audio_tracks=[{"id": "t", "media_ref": "aaaaaaaaaaaa", "start_sec": 1.0}])
    assert stitch.graphics_duration(proj) == pytest.approx(4.0, abs=0.2)


def _video_seconds(path):
    import subprocess
    return float(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                 "stream=duration", "-of", "default=nw=1:nk=1", str(path)],
                                capture_output=True, text=True).stdout.split()[0])


@needs_ffmpeg
def test_picture_and_sound_stay_together_when_a_render_runs_a_little_short(comfy):
    make_clip(comfy.output / "a.mp4", 1.6)
    c = lambda **k: clip("a.mp4", dur=2.0, **k)            # noqa: E731
    out = stitch.render(projects.Project(width=160, height=120), [c(), c(), c()])
    path = comfy.temp / out["media"]["filename"]
    assert _video_seconds(path) == pytest.approx(6.0, abs=0.1)
    assert _audio_seconds(path) == pytest.approx(6.0, abs=0.1)


@needs_ffmpeg
def test_an_audio_lane_whose_file_has_no_sound_is_left_out_and_said(comfy):
    make_clip(comfy.output / "quiet.mp4", 1.0, audio=False)
    proj = projects.Project(width=160, height=120, audio_tracks=[{"id": "t", "kind": "separated", "scene_id": "s1"}])
    out = stitch.render(proj, [clip("quiet.mp4", dur=1.0, scene_id="s1")])
    assert any("audio lane" in w for w in out["warnings"])


@needs_ffmpeg
def test_the_render_is_made_at_the_clips_own_size_not_the_projects(comfy):
    make_clip(comfy.output / "a.mp4", 1.0, size="160x120")
    make_clip(comfy.output / "b.mp4", 1.0, size="96x96")
    spec = lambda name, **k: clip(name, dur=1.0, w=100, h=100, **k)          # noqa: E731  (scene settings say 100x100)
    size = lambda proj, clips: probe(comfy.temp / stitch.render(proj, clips)["media"]["filename"])[1:3]   # noqa: E731
    clips = [spec("a.mp4", scene_id="s1"), spec("b.mp4", scene_id="s2")]
    assert size(projects.Project(width=100, height=100), clips) == (160, 120)              # the first clip
    assert size(projects.Project(width=100, height=100, export_size_from="s2"), clips) == (96, 96)
    assert size(projects.Project(width=100, height=100, export_size_from="project"), clips) == (100, 100)
    assert size(projects.Project(width=100, height=100, export_size_from="gone"), clips) == (160, 120)


def test_a_separated_lane_goes_quiet_with_a_clip_that_is_not_in_the_cut():
    proj = projects.Project(width=160, height=120, audio_tracks=[
        {"id": "a", "kind": "separated", "scene_id": "gone"}, {"id": "b", "kind": "separated", "scene_id": "here"},
        {"id": "c", "media_ref": "aaaaaaaaaaaa", "start_sec": 0}])
    assert [t["id"] for t in stitch._live_tracks(proj, {"here": {}})] == ["b", "c"]


def test_a_separated_lane_starts_where_its_clip_is_in_this_render_plus_its_slide(tmp_path, monkeypatch):
    f = tmp_path / "x.mp4"
    f.write_bytes(b"")
    monkeypatch.setattr(stitch.files, "has_audio", lambda p: True)
    proj = projects.Project(width=160, height=120, audio_tracks=[
        {"id": "a", "kind": "separated", "scene_id": "s2", "start_sec": 99, "offset_sec": 0.5},       # start_sec is the editor's guess, the render's own timeline wins
        {"id": "b", "kind": "separated", "scene_id": "s2", "offset_sec": -9}])
    clips = [{"scene_id": "s1", "dur": 2.0}, {"scene_id": "s2", "dur": 3.0}]
    by = {c["scene_id"]: c for c in clips}
    out = stitch._audio_tracks(proj, by, lambda c: str(f), stitch._clip_starts(clips))
    assert [round(t["start_sec"], 2) for t in out] == [2.5, 0.0]


def test_clip_starts_follow_the_renders_own_clock_gaps_and_overlapping_seams():
    clips = [{"scene_id": "a", "dur": 2.0, "gap_after": 1.0, "transition": "crossfade", "tdur": 0.5},
             {"scene_id": "b", "dur": 3.0, "transition": "crossfade", "tdur": 0.5},
             {"scene_id": "c", "dur": 1.0}]
    assert stitch._clip_starts(clips) == {"a": 0.0, "b": 2.5, "c": 5.0}


# --- a picture render ----------------------------------------------------------


def _picture(path, size=(161, 121)):
    from PIL import Image
    Image.new("RGB", size, (200, 40, 40)).save(path)
    return path


@needs_ffmpeg
def test_a_picture_render_plays_as_a_clip_of_the_length_asked_with_even_sides(comfy):
    _picture(comfy.output / "p.png")
    path = files.clip_path({"filename": "p.png", "subfolder": "", "type": "output", "in": 0, "dur": 1.5})
    seconds, w, h, audio = probe(path)
    assert abs(seconds - 1.5) < 0.2 and (w, h) == (160, 120) and not audio
    assert files.clip_path({"filename": "p.png", "subfolder": "", "type": "output", "in": 0, "dur": 1.5}) == path      # made once
    longer = files.clip_path({"filename": "p.png", "subfolder": "", "type": "output", "in": 0.5, "dur": 2.0})
    assert longer != path and probe(longer)[0] > 2.3            # a window that starts later has the picture for it


@needs_ffmpeg
def test_a_picture_render_trims_previews_and_exports_like_any_clip(comfy):
    _picture(comfy.output / "p.png", (160, 120))
    make_clip(comfy.output / "v.mp4", seconds=1.0)
    spec = {"filename": "p.png", "subfolder": "", "type": "output", "in": 0, "dur": 1.0}
    out = files.temp_file("seg.mp4")
    files.trim(files.clip_path(spec), out, 0, 1.0)
    assert abs(probe(out)[0] - 1.0) < 0.2
    rendered = stitch.render(projects.Project(width=160, height=120), [clip("p.png", dur=1.0), clip("v.mp4", dur=1.0)])
    got = comfy.temp / rendered["media"]["filename"] if rendered["media"].get("type") == "temp" else comfy.output / rendered["media"]["filename"]
    assert abs(probe(got)[0] - 2.0) < 0.3
    thumb = files.temp_file("thumb.jpg")
    files.poster(str(comfy.output / "p.png"), thumb)                 # the timeline's small still of a picture render
    assert os.path.getsize(thumb) > 0
    still = files.temp_file("last.png")
    files.last_frame(files.clip_path(spec), still, 0, 1.0)
    assert os.path.getsize(still) > 0


@needs_ffmpeg
def test_export_of_picked_clips_fits_another_size_and_rate_instead_of_stretching(comfy):
    import subprocess
    from PIL import Image
    make_clip(comfy.output / "wide.mp4", 1.0, size="160x90")
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=white:s=90x90:r=30:d=1.2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    str(comfy.output / "square.mp4")], check=True, capture_output=True)
    out = stitch.concat([{"filename": "wide.mp4", "dur": 1.0}, {"filename": "square.mp4", "dur": 1.0}])
    path = comfy.temp / out["media"]["filename"]
    assert files.dimensions(str(path)) == (160, 90)
    assert _video_seconds(path) == pytest.approx(2.0, abs=0.05) and _audio_seconds(path) == pytest.approx(2.0, abs=0.05)
    shot = comfy.temp / "shot.png"
    subprocess.run(["ffmpeg", "-y", "-ss", "1.5", "-i", str(path), "-frames:v", "1", str(shot)], check=True, capture_output=True)
    line = Image.open(shot).convert("L")
    assert line.getpixel((10, 45)) < 40 and line.getpixel((80, 45)) > 200 and line.getpixel((150, 45)) < 40


@needs_ffmpeg
def test_a_clip_turned_by_its_metadata_gives_its_shown_size(comfy):
    import subprocess
    make_clip(comfy.output / "flat.mp4", 1.0, size="160x90")
    subprocess.run(["ffmpeg", "-y", "-display_rotation", "90", "-i", str(comfy.output / "flat.mp4"), "-c", "copy",
                    str(comfy.output / "phone.mp4")], check=True, capture_output=True)
    assert files.dimensions(str(comfy.output / "phone.mp4")) == (90, 160)


def test_a_seam_longer_than_the_clip_before_it_is_a_hard_cut_on_both_clocks():
    clips = [clip("a.mp4", dur=3.0, scene_id="a"), clip("b.mp4", dur=0.2, transition="crossfade", tdur=1.0, scene_id="b"), clip("c.mp4", scene_id="c")]
    g, _ = stitch.build_filter(clips)
    assert "xfade" not in g
    assert stitch._clip_starts(clips) == pytest.approx({"a": 0, "b": 3.0, "c": 3.2})


@needs_ffmpeg
def test_a_window_shorter_than_a_frame_does_not_fill_the_render(comfy):
    make_clip(comfy.output / "a.mp4", 1.0)
    out = stitch.render(projects.Project(width=160, height=120), [clip("a.mp4", dur=0.005), clip("a.mp4", dur=1.0)])
    assert _video_seconds(comfy.temp / out["media"]["filename"]) == pytest.approx(1.04, abs=0.05)


def test_a_title_is_set_as_the_monitor_sets_it(tmp_path):
    """The background is the lines' own box (line spacing times size, times lines) plus its padding, and the middle of it is the picture's middle."""
    from PIL import Image
    for text, lines in (("CORNER", 1), ("gypsum", 1), ("one\ntwo", 2)):
        overlays.text_png({"text": text, "font_size": 50, "line_spacing": 1.2, "bg_enabled": True, "bg_color": "#ff0000", "bg_opacity": 1, "color": "#ff0000"}, str(tmp_path / "t.png"))
        with Image.open(tmp_path / "t.png") as im:
            x0, y0, x1, y1 = im.getbbox()
            assert y1 - y0 == 60 * lines + 2 * 11, text
            assert abs((x0 + x1) - im.width) <= 1 and abs((y0 + y1) - im.height) <= 1


def test_text_no_font_can_draw_is_named(tmp_path, monkeypatch):
    ov = {"text": "Hi \U0001f98a", "font_size": 20}
    monkeypatch.setattr(overlays.fonts, "WIDE", [])
    overlays.text_png(ov, str(tmp_path / "t.png"))
    assert ov["missing"] == ["\U0001f98a"]
    plain = {"text": "Plain text, 1 2 3!"}
    overlays.text_png(plain, str(tmp_path / "p.png"))
    assert plain["missing"] == []


def test_overlays_keep_their_share_of_the_picture_and_are_faded_once(tmp_path, monkeypatch):
    from PIL import Image
    text = {"kind": "text", "id": "t", "text": "HELLO", "font_size": 40, "opacity": 0.5, "duration_sec": 1}
    pic = tmp_path / "p.png"
    Image.new("RGB", (10, 10)).save(pic)
    image = {"kind": "image", "id": "i", "media_ref": "m", "width_px": 100, "duration_sec": 1}
    sizes = {}
    for scale in (1.0, 2.0):
        ready, paths = overlays.prepare([text, image], None, tempdir=str(tmp_path), image_path=lambda _r: str(pic), scale=scale)
        sizes[scale] = (ready[0]["width_px"], ready[1]["width_px"])
        with Image.open(paths[0]) as im:
            assert im.getextrema()[3][1] == 255                     # opaque here: the see-through is applied when it is laid over the picture
        assert ready[0]["opacity"] == 0.5
    assert sizes[2.0][0] == pytest.approx(2 * sizes[1.0][0], rel=0.05) and sizes[2.0][1] == 200
    assert text["font_size"] == 40 and text["opacity"] == 0.5             # the project itself is not touched


def test_a_font_this_computer_lacks_is_named(tmp_path, monkeypatch):
    monkeypatch.setitem(overlays._FONTS, "impact", ["/nowhere/Impact.ttf"])
    ov = {"text": "x", "font_family": "impact"}
    overlays.text_png(ov, str(tmp_path / "t.png"))
    assert ov["font_gone"] == "impact"
    overlays.text_png(plain := {"text": "x", "font_family": "arial"}, str(tmp_path / "t.png"))
    assert not plain["font_gone"]


def loudest(path):
    import re
    said = subprocess.run(["ffmpeg", "-i", str(path), "-af", "volumedetect", "-vn", "-f", "null", "-"], capture_output=True, text=True).stderr
    return float(re.search(r"max_volume: (-?[\d.]+|-inf) dB", said).group(1))


@needs_ffmpeg
def test_an_exported_clip_has_the_volume_it_has_on_the_timeline(comfy):
    make_clip(comfy.output / "a.mp4", 1.0)
    level = lambda **kw: loudest(comfy.temp / stitch.concat([{"filename": "a.mp4", "in": 0, "dur": 1.0, **kw}])["media"]["filename"])  # noqa: E731
    full = level()
    assert level(volume=0) < -80 and level(volume=0.5) == pytest.approx(full - 6, abs=1)


@needs_ffmpeg
def test_a_see_through_picture_as_a_clip_shows_black_where_it_is_see_through(comfy):
    Image = pytest.importorskip("PIL.Image")
    im = Image.new("RGBA", (64, 64), (0, 255, 0, 0))
    im.paste((255, 0, 0, 255), (32, 0, 64, 64))
    im.save(comfy.output / "p.png")
    out = comfy.temp / "f.png"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", files.still_clip(str(comfy.output / "p.png"), 0.5), "-frames:v", "1", str(out)], check=True)
    seen = Image.open(out).convert("RGB")
    assert max(seen.getpixel((8, 32))) < 12 and seen.getpixel((56, 32))[0] > 230 and seen.getpixel((56, 32))[1] < 25


@needs_ffmpeg
def test_a_render_or_export_that_fails_leaves_nothing_in_the_temp_folder(comfy, monkeypatch):
    make_clip(comfy.output / "a.mp4", 1.0)
    project = projects.create("p")
    project.overlay_tracks = [{"id": "t1", "kind": "text", "text": "Hello", "start_sec": 0, "source_dur": 1}]
    spec = {"filename": "a.mp4", "in": 0, "dur": 1.0}
    real, drawn = files.run, []

    def full(cmd, *a, **k):
        drawn.extend(os.listdir(comfy.temp))
        with open(cmd[-1], "wb") as f:
            f.write(b"half")
        raise files.ClipError("No space left on device")
    monkeypatch.setattr(files, "run", full)
    with pytest.raises(stitch.RenderError):
        stitch.render(project, [spec])
    assert any(n.startswith(overlays.TEXT_PNG) for n in drawn)
    with pytest.raises(stitch.RenderError):
        stitch.concat([spec, spec])
    assert os.listdir(comfy.temp) == []
    monkeypatch.setattr(files, "run", real)
    out = stitch.render(project, [spec])["media"]["filename"]
    assert os.listdir(comfy.temp) == [out]


def test_two_renders_at_once_draw_their_texts_in_files_of_their_own(tmp_path):
    text = [{"id": "t1", "kind": "text", "text": "Hello"}]
    a, b = (overlays.prepare(text, None, tempdir=str(tmp_path), image_path=lambda ref: None)[1] for _ in range(2))
    assert a != b


def test_titles_and_sounds_stay_with_their_picture_when_the_cut_is_shorter_than_the_timeline():
    # a crossfades into b; the timeline has a left out clip of 2 s before c
    clips = [{"at": 0, "dur": 2, "transition": "crossfade", "tdur": 0.5}, {"at": 2, "dur": 2, "gap_after": 1}, {"at": 7, "dur": 2}]
    starts = stitch._starts(clips)
    assert starts == [0, 1.5, 4.5]
    go = stitch._on_the_cut(clips, starts)
    assert go(2.5, 4.0) == (2.0, 3.5)                      # over b
    assert go(1.0, 2.0) == (1.0, 2.0)                      # over a, to its very end
    assert go(7.5, 8.0) == (5.0, 5.5) and go(9.5, 10) == (7.0, 7.5)
    assert go(5.2, 6.8) == (4.5, 4.5)                      # wholly over the left out clip
    assert go(4.5, 7.5) == (4.0, 5.0)
    assert stitch._on_the_cut([{"at": 3, "dur": 1}], [0.0])(1, 3.5) == (0.0, 0.5)
    assert stitch._on_the_cut([{"dur": 1}], [0.0])(1, 3.5) == (1, 3.5)
    kept = stitch._moved_overlays([{"id": 1, "start_sec": 2.5, "duration_sec": 1.5}, {"id": 2, "start_sec": 5.2, "duration_sec": 1}], go)
    assert kept == [{"id": 1, "start_sec": 2.0, "duration_sec": 1.5}]


def test_titles_change_over_in_the_middle_of_a_blend_and_sounds_do_not():
    clips = [{"at": 0, "dur": 2, "transition": "crossfade", "tdur": 0.5}, {"at": 2, "dur": 2}]
    starts = stitch._starts(clips)
    titles, sounds = stitch._on_the_cut(clips, starts, half=True), stitch._on_the_cut(clips, starts)
    assert titles(0, 2) == (0, 1.75) and titles(2, 4) == (1.75, 3.5), "one ends where the other begins"
    assert titles(0, 4) == (0, 3.5) and titles(0.5, 1.2) == (0.5, 1.2)
    assert titles(1.9, 2.0) == (1.9, 2.0), "a title that lives inside the blend alone is not lost"
    assert sounds(0, 2) == (0, 2) and sounds(2, 4) == (1.5, 3.5)


def test_what_lies_on_a_left_out_clip_goes_with_it_the_last_clip_too():
    go = stitch._on_the_cut([{"at": 0, "dur": 2}, {"at": 5, "dur": 2, "left_after": 3}], [0.0, 2.0])
    assert go(3, 4) == (2.0, 2.0) and go(7.5, 9) == (4.0, 4.0)
    assert go(8, 12) == (4.0, 6.0), "past the end of the timeline a sound goes on"
    lanes = [{"id": "gone", "kind": "detached", "start_sec": 2, "source_dur": 3}, {"id": "last", "kind": "detached", "start_sec": 7, "source_dur": 3},
             {"id": "music", "kind": "overlay", "start_sec": 0, "source_dur": 60}, {"id": "over", "kind": "detached", "start_sec": 1, "source_dur": 5},
             {"id": "unknown", "kind": "overlay", "start_sec": 3}, {"id": "own", "kind": "separated", "scene_id": "a", "start_sec": 3, "source_dur": 1}]
    live = stitch._live_tracks(projects.Project(audio_tracks=lanes), {"a": {}}, go)
    assert [t["id"] for t in live] == ["music", "over", "unknown", "own"]


@needs_ffmpeg
def test_the_separated_sound_of_a_left_out_clip_is_not_in_the_render(comfy):
    make_clip(comfy.output / "quiet.mp4", 1.0, audio=False)
    make_clip(comfy.output / "loud.mp4", 1.0)
    lane = {"id": "t", "kind": "detached", "start_sec": 1.0, "source_dur": 1.0, "source_in_sec": 0, "pinned_media": {"filename": "loud.mp4", "subfolder": "", "type": "output"}}
    proj = projects.Project(width=160, height=120, frame_rate=25, audio_tracks=[lane])
    for clips in ([clip("quiet.mp4", dur=1.0, at=0), clip("quiet.mp4", dur=1.0, at=2)], [clip("quiet.mp4", dur=1.0, at=0, left_after=1.0)]):
        out = stitch.render(proj, clips)
        path = comfy.temp / out["media"]["filename"]
        assert loudest(path) < -80 and not out["warnings"]
        assert files.duration(str(path)) == pytest.approx(len(clips), abs=0.1), "and it does not make the video longer"


def pixel(path, at, x, y):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{at:.3f}", "-i", str(path), "-frames:v", "1", "-vf", f"crop=2:2:{x}:{y},scale=1:1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return max(range(3), key=lambda n: raw[n]) if max(raw) > 90 else None


@needs_ffmpeg
def test_a_picture_overlay_is_drawn_whatever_file_it_is(comfy, monkeypatch):
    from PIL import Image
    kinds, moving = sorted(stitch.media._IMAGE_EXT), ["m.gif", "m.webp", "m.png"]
    red, blue = Image.new("RGB", (64, 32), "red"), Image.new("RGB", (64, 32), "blue")
    turned = Image.Exif()
    turned[0x0112] = 6                                                     # stands upright only when it is turned
    red.paste((0, 0, 255), (0, 0, 32, 32))                                  # lying: blue is left; standing: blue is on top
    for ext in kinds:
        red.save(comfy.output / f"s{ext}")
    for ext in (".jpg", ".png", ".webp"):
        red.save(comfy.output / f"t{ext}", exif=turned)
    for name in moving:
        red.save(comfy.output / name, save_all=True, append_images=[blue.copy().point(lambda v: 0)], duration=[400, 400], loop=0)
    make_clip(comfy.output / "a.mp4", 3.0)
    black = subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=black:s=160x120:r=25:d=3", "-pix_fmt", "yuv420p", str(comfy.output / "k.mp4")], capture_output=True)
    assert black.returncode == 0
    monkeypatch.setattr(stitch.media, "is_id", lambda _r: True)
    monkeypatch.setattr(stitch.media, "path_for", lambda ref: comfy.output / ref)

    def drawn(name):
        proj = projects.Project(width=160, height=120, frame_rate=25, overlay_tracks=[{"id": "o", "kind": "image", "media_ref": name, "width_px": 64, "start_sec": 1.0, "duration_sec": 1.6}])
        out = stitch.render(proj, [clip("k.mp4", dur=3.0, at=0)])
        assert not out["warnings"], name
        return comfy.temp / out["media"]["filename"]
    for ext in kinds:
        path = drawn(f"s{ext}")
        assert [pixel(path, 1.5, x, 60) for x in (60, 100)] == [2, 0], ext
        assert pixel(path, 0.5, 60, 60) is None and pixel(path, 2.8, 60, 60) is None
    for ext in (".jpg", ".png", ".webp"):
        path = drawn(f"t{ext}")
        assert [pixel(path, 1.5, 80, y) for y in (20, 100)] == [2, 0], ext
    for name in moving:                                                    # 0.4 s with the picture, 0.4 s black, twice over, from the moment it appears
        path = drawn(name)
        assert [pixel(path, at, 60, 60) for at in (1.2, 1.6, 2.0, 2.4)] == [2, None, 2, None], name
    assert not [f for f in os.listdir(comfy.temp) if f.startswith(overlays.TEXT_PNG)], "what was written for the render is gone"


@needs_ffmpeg
def test_a_clip_that_does_not_say_how_long_it_is_renders(comfy):
    live = comfy.output / "live.webm"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=duration=2:size=160x120:rate=25", "-f", "lavfi", "-i", "sine=duration=2", "-c:v", "libvpx", "-c:a", "libopus", "-live", "1", "-f", "webm", str(live)],
                   check=True, capture_output=True)
    assert files.duration(str(live)) == pytest.approx(2.0, abs=0.05) and files.duration(str(live), sound=True) == pytest.approx(2.0, abs=0.05)
    out = stitch.render(projects.Project(width=160, height=120, frame_rate=25), [clip("live.webm")])
    assert files.duration(str(comfy.temp / out["media"]["filename"])) == pytest.approx(2.0, abs=0.05)


def test_a_short_clip_from_the_bin_is_not_told_to_be_generated():
    assert "generate" not in stitch._mend({"bin_media_ref": "m"}) and "enerate it again" in stitch._mend({"filename": "a"}, "G")


@needs_ffmpeg
def test_a_clip_of_wide_pixels_keeps_its_shape(comfy):
    from core import media
    wide = comfy.output / "wide.mp4"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=black:s=80x80:r=25:d=1,drawbox=x=0:y=0:w=40:h=80:color=red:t=fill,setsar=2", "-pix_fmt", "yuv420p", str(wide)], check=True, capture_output=True)
    assert files.dimensions(str(wide)) == (160, 80) == tuple(media._dims(wide, "video"))
    out = stitch.render(projects.Project(width=160, height=80, frame_rate=25), [clip("wide.mp4", dur=1.0)])
    path = comfy.temp / out["media"]["filename"]
    assert files.dimensions(str(path)) == (160, 80)
    assert [pixel(path, 0.5, x, 40) for x in (4, 70, 90)] == [0, 0, None], "no black bars, and the red half is half"
    png = str(comfy.temp / "last.png")
    files.last_frame(str(wide), png, 0, 1.0)
    from PIL import Image
    with Image.open(png) as im:
        assert im.size == (160, 80)


@needs_ffmpeg
def test_a_title_at_the_end_of_the_timeline_is_in_a_render_with_a_crossfade(comfy):
    make_clip(comfy.output / "a.mp4", 2.0)
    proj = projects.Project(width=160, height=120, frame_rate=25)
    two = lambda: [clip("a.mp4", at=0, transition="crossfade", tdur=0.64), clip("a.mp4", at=2.0)]         # noqa: E731

    def last(title):
        proj.overlay_tracks = [{"id": "t", "kind": "text", "text": "END", "font_size": 60, "start_sec": 3.5, "duration_sec": 0.5}] if title else []
        out = str(comfy.temp / stitch.render(proj, two())["media"]["filename"])
        import subprocess
        return subprocess.run(["ffmpeg", "-v", "error", "-ss", "3.2", "-i", out, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    assert last(True) != last(False)


@needs_ffmpeg
def test_many_pauses_shorter_than_a_frame_keep_picture_and_sound_together(comfy):
    import subprocess
    make_clip(comfy.output / "a.mp4", 1.0)
    out = stitch.render(projects.Project(width=160, height=120, frame_rate=25), [clip("a.mp4", dur=1.0, gap_after=0.01) for _ in range(10)])
    said = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=duration", "-of", "csv=p=0", str(comfy.temp / out["media"]["filename"])],
                          capture_output=True, text=True, check=True).stdout.split()
    assert abs(float(said[0].strip(",")) - float(said[1].strip(","))) < 0.05


@needs_ffmpeg
def test_the_projects_own_size_is_the_one_it_generates_at(comfy):
    make_clip(comfy.output / "a.mp4", 1.0)
    proj = projects.Project(width=160, height=120, export_size_from="project")
    for size, want in (([320, 176], (320, 176)), (None, (160, 120)), ([0, 5], (160, 120)), (["a", 5], (160, 120))):
        out = stitch.render(proj, [clip("a.mp4", dur=0.5)], size=size)
        assert files.dimensions(str(comfy.temp / out["media"]["filename"])) == want


@needs_ffmpeg
@pytest.mark.parametrize("durs, tdur, fps", [((2.51, 2.0), 1 / 24, 24), ((2.51, 2.0, 1.27, 2.0), 1 / 24, 24), ((1.31, 1.0, 1.0), 0.02, 25), ((1.31, 1.27, 1.0, 1.49), 0.3, 30)])
def test_a_blend_after_a_clip_that_is_not_whole_frames_keeps_every_picture(comfy, durs, tdur, fps):
    make_clip(comfy.output / "a.mp4", 3.0)
    clips = [clip("a.mp4", dur=d, fps=fps, transition="crossfade", tdur=tdur) for d in durs]
    out = stitch.render(projects.Project(width=160, height=120, frame_rate=fps), clips)
    path = comfy.temp / out["media"]["filename"]
    frames = int(files.subprocess.run([files.ffmpeg().replace("ffmpeg", "ffprobe"), "-v", "error", "-count_frames", "-select_streams", "v", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)],
                                      capture_output=True, text=True).stdout.strip().strip(","))
    assert frames / fps == pytest.approx(sum(durs) - tdur * (len(durs) - 1), abs=1.01 / fps)


@needs_ffmpeg
def test_the_timeline_gets_the_outline_of_a_files_sound(comfy):
    from modules.output.render import serving
    make_sound_window(comfy.output / "late.mp4", 1.0, 3.0)
    got = serving.peaks({"filename": "late.mp4"})
    loud = [i / got["rate"] for i, v in enumerate(got["peaks"]) if v > 10]
    assert loud[0] == pytest.approx(1.0, abs=0.15) and loud[-1] == pytest.approx(3.0, abs=0.15) and max(got["peaks"]) <= 255
    assert serving.peaks({"filename": "late.mp4"}) == got
    make_clip(comfy.output / "mute.mp4", 1.0, audio=False)
    for q in ({"filename": "mute.mp4"}, {"filename": "gone.mp4"}, {"filename": "../../late.mp4", "type": "temp"}, {"bin": "nothing"}, {}):
        assert serving.peaks(q)["peaks"] == [], q


def test_a_missing_file_says_which_clip(comfy):
    with pytest.raises(stitch.RenderError, match="Scene 3: "):
        stitch.render(projects.Project(width=160, height=120), [{"filename": "gone.mp4", "scene_no": 3, "dur": 1.0}])
