"""The Video input card: which frames of a reference video, at what rate and size, reach the model."""

import json
import shutil
import subprocess

import pytest

from client import stations, videoprep
from core import config, media, video_pipe

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
BLANK = {"fps": 0, "skip_first": 0, "cut_last": 0, "every_nth": 1, "frame_cap": 0, "width": 0, "height": 0, "fit": "crop", "multiple_of": 1,
         "crop_left": 0, "crop_right": 0, "crop_top": 0, "crop_bottom": 0}


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MEDIA_DIR", tmp_path / "media")
    monkeypatch.setattr(media, "MEDIA_DIR", tmp_path / "media", raising=False)
    (tmp_path / "media").mkdir()
    return tmp_path


def clip(path, seconds=2, rate=24, size="96x64", sound=True):
    """Every frame is darker or lighter than the one before: its brightness says which one it is."""
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=black:s={size}:r={rate}:d={seconds},format=gray,geq=lum='16+4*N'",
                    *(["-f", "lavfi", "-i", f"sine=440:d={seconds}"] if sound else []), "-c:v", "libx264", "-crf", "1", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def frames(path):
    info = videoprep._info(path)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", "format=gray", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    one = info["w"] * info["h"]
    return [raw[i * one + one // 2 + info["w"] // 2] for i in range(len(raw) // one)], info


def seconds(path, stream):
    return float(subprocess.run(["ffprobe", "-v", "error", "-select_streams", stream, "-show_entries", "stream=duration", "-of", "csv=p=0", str(path)],
                                capture_output=True, text=True, check=True).stdout.strip())


@needs_ffmpeg
def test_skip_cut_every_nth_and_the_cap_pick_the_frames_and_the_sound_stays_with_them(folder):
    src = clip(folder / "a.mp4")
    whole, _ = frames(src)
    out = videoprep.ready(src, {**BLANK, "skip_first": 6, "cut_last": 10, "every_nth": 2})
    got, info = frames(out)
    want = whole[6:38:2]
    assert len(got) == len(want) and all(abs(a - b) <= 2 for a, b in zip(got, want))
    assert info["fps"] == pytest.approx(12) and info["sound"]
    assert seconds(out, "v:0") == pytest.approx(32 / 24, abs=0.05) and seconds(out, "a:0") == pytest.approx(32 / 24, abs=0.05)
    assert len(frames(videoprep.ready(src, {**BLANK, "skip_first": 6, "frame_cap": 7}))[0]) == 7


@needs_ffmpeg
def test_another_rate_keeps_the_length(folder):
    src = clip(folder / "a.mp4", rate=30, sound=False)
    got, info = frames(videoprep.ready(src, {**BLANK, "fps": 10}))
    assert len(got) == 20 and info["fps"] == pytest.approx(10) and not info["sound"]


@needs_ffmpeg
@pytest.mark.parametrize("fit", ["crop", "pad", "stretch"])
def test_the_picture_is_cropped_and_brought_to_the_size(folder, fit):
    src = clip(folder / "a.mp4", seconds=0.5, sound=False)
    _, info = frames(videoprep.ready(src, {**BLANK, "crop_left": 50, "width": 100, "height": 70, "fit": fit, "multiple_of": 32}))
    assert (info["w"], info["h"]) == (96, 64)


def test_one_side_given_the_other_follows_the_shape():
    assert videoprep.picture_size(1920, 1080, {**BLANK, "width": 960}) == ((1920, 1080, 0, 0), (960, 540))
    assert videoprep.picture_size(1920, 1080, {**BLANK, "crop_left": 25, "crop_right": 25, "height": 540, "multiple_of": 32}) == ((960, 1080, 480, 0), (480, 512))
    assert videoprep.picture_size(101, 51, BLANK)[1] == (100, 50), "the encoder needs even sides"


def test_a_clip_with_nothing_left_says_so():
    with pytest.raises(video_pipe.ClipError, match="nothing is left of it: it has 20 frames"):
        videoprep.frames_kept(20, 24, {**BLANK, "skip_first": 15, "cut_last": 10})
    with pytest.raises(video_pipe.ClipError, match="leaves no picture"):
        videoprep.picture_size(64, 64, {**BLANK, "crop_left": 60, "crop_right": 40})


@needs_ffmpeg
def test_the_run_gets_the_prepared_clip_and_the_same_settings_do_not_make_it_again(folder, monkeypatch):
    src = clip(folder / "media" / "0123456789ab.mp4", seconds=1, sound=False)
    monkeypatch.setattr(media, "path_for", lambda mid: src)
    monkeypatch.setattr(media, "get", lambda mid: {"name": "walk.mov"})
    slot = {"id": "ref", "roles": [{"at": "assets.reference_1", "input": "media_id"}], "inputs": {"media_id": "0123456789ab"}}
    plain = stations._media_of([slot])["reference_1"][0]
    ready = lambda **o: {**slot, "inputs": {**slot["inputs"], "prepare": json.dumps({**BLANK, **o})}}  # noqa: E731
    got = stations._media_of([ready(skip_first=10)])["reference_1"][0]
    assert got["sha256"] != plain["sha256"] and got["name"] == "0123456789ab.mp4"
    assert len(frames(stations.MEDIA_FILES[got["sha256"]])[0]) == 14
    monkeypatch.setattr(videoprep, "_info", lambda path: pytest.fail("made again"))
    assert stations._media_of([ready(skip_first=10)])["reference_1"][0] == got
    monkeypatch.undo()
    monkeypatch.setattr(config, "MEDIA_DIR", folder / "media")
    monkeypatch.setattr(media, "path_for", lambda mid: src)
    monkeypatch.setattr(media, "get", lambda mid: {"name": "walk.mov"})
    told = []
    stations._media_of([ready(skip_first=100)], None, told)
    assert told == ["The reference video walk.mov cannot be prepared: nothing is left of it: it has 24 frames at 24 FPS, and 100 are skipped at the start and 0 cut at the end. Change it in Project > Video input."]


@needs_ffmpeg
def test_only_the_last_used_clips_are_kept(folder, monkeypatch):
    monkeypatch.setattr(videoprep, "KEEP", 2)
    src = clip(folder / "a.mp4", seconds=0.5, sound=False)
    first = videoprep.ready(src, {**BLANK, "skip_first": 1})
    videoprep.ready(src, {**BLANK, "skip_first": 2})
    assert videoprep.ready(src, {**BLANK, "skip_first": 1}) == first
    videoprep.ready(src, {**BLANK, "skip_first": 3})
    assert first.is_file() and len(list(first.parent.glob("*"))) == 2


@needs_ffmpeg
def test_a_sound_that_starts_after_the_picture_keeps_its_place(folder):
    from modules.output.render.tests.clips import heard, make_sound_window
    src = make_sound_window(folder / "late.mp4", 1.0, 3.0)
    [(begins, _ends)] = heard(videoprep.ready(src, {**BLANK, "skip_first": 12}))          # 12 of 25 frames a second
    assert abs(begins - 0.52) < 0.12
