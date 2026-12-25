"""Every video FunUI writes plays with the colours it was made from."""
import json
import os
import subprocess

import pytest

from modules.output.render import files, stitch
from shared.video import COLOURS

RED = (200, 60, 40)


def _clip(path, *tags, matrix="smpte170m", size="1280x720"):
    subprocess.run([files.ffmpeg(), "-y", "-v", "error", "-f", "lavfi", "-i", f"color=c=0x{'%02x%02x%02x' % RED}:s={size}:r=25:d=1,format=rgb24",
                    "-vf", f"scale=out_color_matrix={matrix}:out_range=tv", "-c:v", "libx264", "-pix_fmt", "yuv420p", *tags, str(path)], check=True)
    return str(path)


def _said(path):
    out = subprocess.run([files.ffmpeg().replace("ffmpeg", "ffprobe"), "-v", "error", "-select_streams", "v", "-show_entries",
                          "stream=color_space,color_range,color_primaries,color_transfer", "-of", "json", path], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)["streams"][0]


def _shown(path, at):
    """The colour a player that follows the file's own note shows at a moment."""
    raw = subprocess.run([files.ffmpeg(), "-v", "error", "-ss", str(at), "-i", path, "-frames:v", "1", "-vf", "scale=in_color_matrix=smpte170m",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return tuple(raw[:3])


@pytest.mark.parametrize("names", [("ours", "camera"), ("camera", "ours")])
def test_clips_with_different_colour_notes_join_in_the_right_colours(tmp_path, monkeypatch, names):
    made = {"ours": _clip(tmp_path / "ours.mp4", *COLOURS),
            "camera": _clip(tmp_path / "camera.mp4", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", matrix="bt709")}
    monkeypatch.setattr(files, "clip_path", lambda c: made[c["name"]])
    monkeypatch.setattr(files, "temp_file", lambda name: str(tmp_path / name))
    monkeypatch.setattr(stitch, "_clip_spec_ok", lambda c: True)
    done = stitch.concat([{"name": n, "in": 0, "dur": 1.0, "w": 1280, "h": 720} for n in names])
    out = os.path.join(tmp_path, done["media"]["filename"])
    assert _said(out)["color_space"] == "smpte170m" and _said(out)["color_range"] == "tv"
    for at in (0.4, 1.4):
        assert all(abs(a - b) <= 5 for a, b in zip(_shown(out, at), RED)), (at, _shown(out, at))


def test_a_cut_clip_keeps_its_own_colour_note(tmp_path):
    out = str(tmp_path / "cut.mp4")
    files.trim(_clip(tmp_path / "ours.mp4", *COLOURS), out, 0, 0.5)
    assert _said(out)["color_space"] == "smpte170m"
