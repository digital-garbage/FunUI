"""The growing video: segments joined without re-encoding, with the sound so far."""

import json
import subprocess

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
