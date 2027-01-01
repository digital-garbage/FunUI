"""The growing video: segments joined without re-encoding, with the sound so far."""

import json
import os
import subprocess
import sys
import time

import pytest
import torch

from engine.models.h3 import live, server

pytestmark = pytest.mark.skipif(subprocess.run(["which", "ffmpeg"], capture_output=True).returncode != 0, reason="needs ffmpeg")


def probe(data, tmp_path):
    f = tmp_path / "x.mp4"
    f.write_bytes(data)
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=codec_type,codec_name,nb_read_frames", "-of", "json", str(f)],
                         capture_output=True, text=True, check=True)
    return {s["codec_type"]: s for s in json.loads(out.stdout)["streams"]}


def test_snapshots_grow_and_keep_every_frame(tmp_path):
    video = live.LiveVideo(24, "job-1")
    try:
        video.add(torch.rand(12, 32, 48, 3))
        first = probe(video.snapshot(), tmp_path)
        assert int(first["video"]["nb_read_frames"]) == 12 and "audio" not in first
        video.add(torch.rand(8, 32, 48, 3))
        sound = server.wav_bytes(torch.zeros(2, 32000 * 2), 32000)
        second = probe(video.snapshot(sound), tmp_path)
        assert int(second["video"]["nb_read_frames"]) == 20 and "audio" in second
        assert video.frames == 20
    finally:
        video.close()


def test_nothing_made_yet_is_said_plainly():
    video = live.LiveVideo(24)
    try:
        with pytest.raises(ValueError, match="Nothing has been made"):
            video.snapshot()
    finally:
        video.close()


@pytest.mark.parametrize("codec,name", [("h264", "h264"), ("h265", "hevc"), ("av1", "av1")])
def test_each_part_is_encoded_once_in_the_chosen_codec_and_joins_as_it_is(tmp_path, codec, name):
    video = live.LiveVideo(24, "job-codec")
    try:
        video.encode_as({"codec": codec, "encoder": "cpu", "quality": "standard"})
        for _ in range(3):
            video.add(torch.rand(8, 64, 64, 3))
        whole = probe(video.snapshot(), tmp_path)
        assert whole["video"]["codec_name"] == name
        assert int(whole["video"]["nb_read_frames"]) == 24
        part = video.part()
        assert part and int(probe(part, tmp_path)["video"]["nb_read_frames"]) == 24
    finally:
        video.close()


@pytest.mark.parametrize("codec,name", [("h264", "h264"), ("h265", "hevc"), ("av1", "av1")])
def test_the_parts_of_a_streamed_video_join_on_the_other_computer_in_every_codec(tmp_path, codec, name):
    from core import video_pipe
    video, rate, parts, pcm = live.LiveVideo(24, "job-parts"), 48000, [], b""
    try:
        video.encode_as({"codec": codec, "encoder": "cpu", "quality": "standard"})
        for k, frames in enumerate((22, 17, 25)):
            t = torch.arange(int(frames * rate / 24)) / rate
            wav = server.wav_bytes((torch.sin(t * 6.283 * (300 + 100 * k)) * 0.5).repeat(2, 1), rate)
            pcm += wav[44:]
            video.add(torch.rand(frames, 64, 64, 3), wav)
            parts.append(tmp_path / f"piece{k}.mov")                # named as the app keeps them, whatever is inside
            parts[-1].write_bytes(video.part())
    finally:
        video.close()
    out = tmp_path / "whole.mp4"
    video_pipe.join_files(parts, out, tmp_path)
    whole = probe(out.read_bytes(), tmp_path)
    assert whole["video"]["codec_name"] == name and int(whole["video"]["nb_read_frames"]) == 64
    assert whole["audio"]["codec_name"] == "aac"
    sound = b"".join(subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(p), "-map", "0:a", "-f", "s16le", "-"], capture_output=True, check=True).stdout for p in parts)
    assert sound == pcm                                             # nothing lost and nothing added at a join
    times = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=start_time,duration", "-of", "csv=p=0", str(out)], capture_output=True, text=True).stdout.split()
    assert all(abs(float(t.split(",")[0])) < 0.001 and abs(float(t.split(",")[1]) - 64 / 24) < 0.01 for t in times)
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".join")]


def test_an_av1_segment_never_needs_plain_samples_in_mp4():
    """ffmpeg before 6.1 refuses them there."""
    assert "pcm_s16le" not in live.LiveVideo._sound("mp4") and "pcm_s16le" in live.LiveVideo._sound("mov")


def test_a_card_encoder_that_refuses_moves_the_rest_to_the_cpu_with_a_note(tmp_path, monkeypatch):
    notes = []
    monkeypatch.setattr(server, "_GPU_ENCODER_REFUSED", set())
    video = live.LiveVideo(24, "job-gpu")
    try:
        video.encode_as({"codec": "h264", "encoder": "gpu", "quality": "standard"}, notes.append)
        video.add(torch.rand(8, 64, 64, 3))
        video.add(torch.rand(8, 64, 64, 3))
        assert int(probe(video.snapshot(), tmp_path)["video"]["nb_read_frames"]) == 16
        assert "h264" in server._GPU_ENCODER_REFUSED or not notes
    finally:
        video.close()


@pytest.mark.parametrize("codec,encoder", [("h265", "libx265"), ("av1", "libsvtav1")])
def test_a_codec_this_ffmpeg_cannot_write_is_saved_as_h264_from_the_first_part_on(tmp_path, monkeypatch, codec, encoder):
    from core import video_pipe
    notes, real = [], live._run

    def without(cmd, limit, **options):
        if encoder in cmd:
            return subprocess.CompletedProcess(cmd, 1, stderr=b"Unknown encoder")
        return real(cmd, limit, **options)
    monkeypatch.setattr(live, "_run", without)
    video, parts = live.LiveVideo(24, "job-h264"), []
    try:
        video.encode_as({"codec": codec, "encoder": "cpu", "quality": "standard"}, notes.append)
        for k in range(2):
            video.add(torch.rand(12, 64, 64, 3), server.wav_bytes(torch.zeros(2, 24000), 48000))
            parts.append(tmp_path / f"p{k}")
            parts[-1].write_bytes(video.part())
    finally:
        video.close()
    video_pipe.join_files(parts, tmp_path / "whole.mp4", tmp_path)
    whole = probe((tmp_path / "whole.mp4").read_bytes(), tmp_path)
    assert whole["video"]["codec_name"] == "h264" and int(whole["video"]["nb_read_frames"]) == 24 and whole["audio"]["codec_name"] == "aac"
    assert len(notes) == 2 and "setting is CPU" in notes[0] and "saved as H.264" in notes[1]


def test_a_codec_that_fails_after_the_first_part_is_not_swapped_for_another(monkeypatch):
    real, seen = live._run, []

    def later(cmd, limit, **options):
        seen.append(cmd)
        return real(cmd, limit, **options) if len(seen) == 1 else subprocess.CompletedProcess(cmd, 1, stderr=b"no space left")
    monkeypatch.setattr(live, "_run", later)
    video = live.LiveVideo(24, "job-mix")
    try:
        video.encode_as({"codec": "h265", "encoder": "cpu", "quality": "standard"})
        video.add(torch.rand(8, 64, 64, 3))
        video.wait()
        video.add(torch.rand(8, 64, 64, 3))
        with pytest.raises(ValueError, match="no space left"):
            video.wait()
    finally:
        video.close()


@pytest.mark.skipif(not live._NICE, reason="needs nice")
def test_the_encoder_gives_way_to_the_server_and_is_still_ended_when_it_is_stuck():
    ask = "import os, sys; sys.stdout.write(str(os.nice(0)))"
    done = live._run([sys.executable, "-c", ask], 20, stdout=subprocess.PIPE)
    assert int(done.stdout) >= min(19, os.nice(0) + 10)
    began = time.monotonic()
    assert live._run([sys.executable, "-c", "import time; time.sleep(60)"], 1, stderr=subprocess.PIPE).returncode == -9
    assert time.monotonic() - began < 20


def test_the_log_says_which_encoder_saved_the_video_and_why_when_it_is_the_cpu(monkeypatch):
    monkeypatch.setattr(server, "_GPU_ENCODER_REFUSED", {"h264"})
    notes = []
    video = live.LiveVideo(24)
    try:
        video.encode_as({"encoder": "auto"}, notes.append)
        assert not video.gpu and "refused to start for H.264 earlier" in notes[-1]
        video.encode_as({"encoder": "cpu"}, notes.append)
        assert "setting is CPU" in notes[-1]
    finally:
        video.close()
    monkeypatch.setattr(server, "_GPU_ENCODER_REFUSED", set())
    monkeypatch.setattr(server, "_encode_mp4", lambda *a: b"video")
    for encoder, said in (("auto", "saved by the graphics card's encoder (H.264)"), ("cpu", "saved on the CPU (H.264): the Video encoder setting is CPU")):
        notes.clear()
        server.mp4_bytes(torch.zeros(1, 16, 16, 3), b"", 24, "job", encode={"encoder": encoder}, note=notes.append)
        assert notes == [said]
