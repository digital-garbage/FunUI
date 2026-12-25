"""Real ffmpeg, a fake ComfyUI folder pair, and clips made on the spot."""

import shutil
import subprocess

import pytest

from core import config

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")


@pytest.fixture
def comfy(tmp_path, monkeypatch):
    """ComfyUI's output and temp folders, plus FunUI's own stores, all under tmp_path."""
    from modules.output.render import files
    out, temp = tmp_path / "output", tmp_path / "temp"
    out.mkdir(), temp.mkdir()
    monkeypatch.setattr(files, "comfy_dir", lambda kind: str(out if kind == "output" else temp))
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "projects")
    monkeypatch.setattr(config, "MEDIA_DIR", tmp_path / "media")
    return type("Comfy", (), {"output": out, "temp": temp, "root": tmp_path})


def make_clip(path, seconds=2.0, size="160x120", rate=25, audio=True, faststart=True):
    """A real mp4: a test pattern, with a sine tone unless `audio` is False."""
    cmd = ["ffmpeg", "-y", "-f", "lavfi", "-i", f"testsrc=duration={seconds}:size={size}:rate={rate}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if audio:
        cmd += ["-c:a", "aac"]
    if faststart:
        cmd += ["-movflags", "+faststart"]
    cmd += [str(path)]
    subprocess.run(cmd, check=True, capture_output=True)
    return path


def make_sound_window(path, begins, ends, seconds=3.0):
    """An mp4 of `seconds` whose sound stream itself starts and ends inside the picture, as an editor or a screen recorder writes it."""
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc=duration={seconds}:size=160x120:rate=25",
                    "-itsoffset", str(begins), "-f", "lavfi", "-i", f"sine=frequency=440:duration={ends - begins}",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)], check=True, capture_output=True)
    return path


def heard(path):
    """[(from, to)] the seconds in which a file sounds, as a player hears it."""
    import array
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-af", "aresample=first_pts=0", "-ac", "1", "-ar", "8000", "-f", "s16le", "-"],
                         check=True, capture_output=True).stdout
    pcm, step, out = array.array("h", raw), 400, []
    for i in range(0, len(pcm), step):
        if max(map(abs, pcm[i:i + step])) > 300:
            if out and abs(out[-1][1] - i / 8000) < 1e-6:
                out[-1][1] = (i + step) / 8000
            else:
                out.append([i / 8000, (i + step) / 8000])
    return [tuple(x) for x in out]


def probe(path):
    """(duration seconds, width, height, has audio) of a real file."""
    import json
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height:format=duration",
                          "-of", "json", str(path)], check=True, capture_output=True, text=True).stdout
    data = json.loads(out)
    video = next(s for s in data["streams"] if s["codec_type"] == "video")
    return (float(data["format"]["duration"]), video["width"], video["height"],
            any(s["codec_type"] == "audio" for s in data["streams"]))
