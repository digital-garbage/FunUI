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
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=codec_type,nb_read_frames", "-of", "json", str(f)],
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
