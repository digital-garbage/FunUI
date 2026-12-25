"""Where a clip's bytes are, and whether a browser can play them.

A clip is named the way the server names a file (filename, subfolder, type) or by a
media-library id. Names come out of a saved project, so they are never trusted as
paths: every one is resolved under the output or temp folder and refused if it
leaves it.

MP4 detail that cost real debugging in v4: the video saver writes the `moov`
index AFTER the picture data. A browser can play such a file from the start but a
deep seek into it is undecodable. So a file is served only when its `moov` is in
front (or has been remuxed to put it there), and a file with no `moov` at all is
still being written -- never served, because the same URL would later return
different bytes under a browser that is mid-stream.
"""

from __future__ import annotations

import contextlib
import errno
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

from shared.pictures import square
from shared.video import COLOURS, KEYFRAMES

from ..._core import media, video_pipe

ISOBMFF = (".mp4", ".m4v", ".mov")          # containers where moov/mdat order applies

REENCODE_CRF = "16"                         # re-encodes of a finished clip (preview, trim, stitch): visually clean, not libx264's 23
AUDIO_RATE = 48000                          # every exported part is made at this rate, so parts can be joined

ClipError, FFMPEG_MISSING, ffmpeg = video_pipe.ClipError, video_pipe.FFMPEG_MISSING, video_pipe.ffmpeg


def comfy_dir(kind: str) -> str | None:
    return video_pipe.comfy_dir(kind)


def comfy_path(filename, subfolder="", kind="output") -> str | None:
    return video_pipe.comfy_path(filename, subfolder, kind, comfy_dir)    # through this module's comfy_dir, which tests replace


PICTURES = (".png", ".jpg", ".jpeg", ".webp")
STILL_FPS = 24


def is_picture(path: str) -> bool:
    return str(path).lower().endswith(PICTURES)


def still_clip(path: str, seconds: float) -> str:
    """A picture file played as a clip: the picture held for `seconds`, made once and kept in the temp folder.

    Everything after a render (the monitor, trims, the last frame, export) reads clips, so a picture render becomes one
    here, at the one place they all ask for a file. Without sound; the sides are made even for H.264."""
    seconds = max(0.1, round(float(seconds or 0), 2))
    sig = signature(path)
    out = temp_file("funui_still_" + hashlib.md5(f"{path}|{sig[0]}|{sig[1]}|{seconds}".encode()).hexdigest()[:16] + ".mp4")
    if not os.path.isfile(out):
        part = f"{out}.{os.getpid()}.{threading.get_ident()}.part.mp4"       # written aside, under a name of its own: a failed or a second encode is never served
        try:
            run([ffmpeg(), "-y", "-loop", "1", "-framerate", str(STILL_FPS), "-i", path, "-t", f"{seconds:.2f}",
                 "-vf", "format=gbrap,premultiply=inplace=1,scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-crf", REENCODE_CRF, "-pix_fmt", "yuv420p", *COLOURS,
                 "-movflags", "+faststart", part], timeout=120 + 4 * seconds)
            os.replace(part, out)
        finally:
            if os.path.exists(part):
                os.remove(part)
    if not os.path.isfile(out) or os.path.getsize(out) == 0:
        raise ClipError("a picture could not be turned into a clip")
    return out


def clip_path(clip: dict) -> str:
    """The file a clip spec points at: a media-library id, or a file of the server (a picture comes back as a clip of the length asked)."""
    ref = clip.get("bin_media_ref")
    if ref:
        found = media.path_for(ref) if media.is_id(ref) else None
        if found is None:
            raise ClipError("A media file in this clip is gone from the library: it may have been deleted.")
        return str(found)
    path = comfy_path(clip.get("filename"), clip.get("subfolder") or "", clip.get("type") or "output")
    if not path or not os.path.isfile(path):
        raise ClipError("A clip's file is not on disk: generate it again, then try this.")
    if is_picture(path):
        return still_clip(path, float(clip.get("in") or 0) + float(clip.get("dur") or 1))
    return path


def is_isobmff(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in ISOBMFF


def moov_position(path: str) -> str:
    """"front" (playable and seekable), "end" (complete, but undecodable on a deep seek: remux
    it), or "none" (no index anywhere: still being written, or a save was aborted)."""
    try:
        size = os.stat(path).st_size
        seen_mdat = False
        offset = 0
        with open(path, "rb") as f:
            while offset + 8 <= size:
                f.seek(offset)
                header = f.read(8)
                if len(header) < 8:
                    break
                box = int.from_bytes(header[:4], "big")
                kind = header[4:8]
                if kind == b"moov":
                    return "end" if seen_mdat else "front"
                if kind == b"mdat":
                    seen_mdat = True
                if box == 1:                  # 64-bit size follows
                    ext = f.read(8)
                    if len(ext) < 8:
                        break
                    box = int.from_bytes(ext, "big")
                elif box == 0:                # runs to EOF: an mdat still being streamed out
                    return "none"
                if box < 8:
                    break
                offset += box
    except OSError:
        pass
    return "none"


def signature(path: str) -> tuple:
    """(mtime_ns, size): the same pair means the same bytes, for cache keys."""
    st = os.stat(path)
    return (st.st_mtime_ns, st.st_size)


# A clip stored in wide or narrow pixels (some cameras, discs) as it is shown: in square ones.
SQUARE = "scale=round(iw*sar):ih,setsar=1"


# A sound that starts later than the picture keeps its place: silence is put in front of it.
IN_PLACE = "aresample=first_pts=0"


# areverse gives the frames their old times in turn; frames of different lengths would then overlap, so the samples are counted anew.
REVERSED = "areverse,asetpts=N/SR/TB"


def backwards(dur=None) -> str:
    """The filter that plays a sound backwards with its picture: a sound shorter than the `dur` seconds of picture then starts later."""
    return f"{IN_PLACE},{f'apad=whole_dur={float(dur):.4f},' if dur else ''}{REVERSED}"


def run(cmd: list[str], timeout: float = 3600) -> None:
    """Runs an ffmpeg command. It reports only errors, so the message holds the reason and not its statistics.
    A failed one leaves no file: what it had begun would pass for the finished one (the output is the command's last word)."""
    try:
        _run(cmd, timeout)
    except ClipError:
        if cmd[-1] not in (b for a, b in zip(cmd, cmd[1:]) if a == "-i") and os.path.isfile(cmd[-1]):
            with contextlib.suppress(OSError):
                os.remove(cmd[-1])
        raise


def _run(cmd: list[str], timeout: float) -> None:
    at = next((i for i, part in enumerate(cmd) if part == "-y"), None)
    if at is not None:
        cmd = [*cmd[:at + 1], "-v", "error", *cmd[at + 1:]]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise ClipError("ffmpeg did not finish in time") from None
    if proc.returncode != 0:
        raise ClipError(_full(cmd, proc.stderr or "") or _damaged(cmd) or (proc.stderr or "ffmpeg failed")[-1000:])


def _full(cmd: list[str], said: str) -> str:
    """The disk the file was going to has no room: in words, with ffmpeg's own kept for what recognises it."""
    word = next((os.strerror(code) for code in (errno.ENOSPC, errno.EDQUOT) if os.strerror(code) in said), "")
    return f"the disk that holds {os.path.dirname(os.path.abspath(cmd[-1]))} is full ({word}). Make room on it, then try again." if word else ""


def _damaged(cmd: list[str]) -> str:
    """Which file a failed command could not read, in words, or "" when every one opens or nothing here can tell."""
    if not shutil.which("ffprobe"):
        return ""
    for flag, path in zip(cmd, cmd[1:]):
        if flag == "-i" and os.path.isfile(path) and dimensions(path) is None and not has_audio(path):
            known = media.get(Path(path).stem) if media.is_id(Path(path).stem) else None
            return f"{(known or {}).get('name') or os.path.basename(path)} cannot be read: the file is damaged or cut off. Add it again, or generate that clip again."
    return ""


LONG_GRAPH = 30000            # characters: one argument may hold 128 KB on Linux and far less on Windows


@contextlib.contextmanager
def graph_args(graph: str):
    """The arguments that hand ffmpeg its filter graph: in the command, or in a file when it is long (hundreds of clips)."""
    if len(graph) < LONG_GRAPH:
        yield ["-filter_complex", graph]
        return
    fd, path = tempfile.mkstemp(suffix=".txt", prefix="funui_graph_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(graph)
        yield [_graph_file_option(), path]
    finally:
        os.remove(path)


def _graph_file_option() -> str:
    """ffmpeg 7 renamed the option, and 8 dropped the old name."""
    said = subprocess.run([ffmpeg(), "-version"], capture_output=True, text=True, timeout=30).stdout
    major = re.match(r"ffmpeg version n?(\d+)\.", said)
    return "-filter_complex_script" if major and int(major.group(1)) < 7 else "-/filter_complex"


def remux_faststart(src: str, out: str) -> None:
    """Copy the streams (no re-encode) with the index moved to the front."""
    run([ffmpeg(), "-y", "-i", src, "-c", "copy", "-movflags", "+faststart", out])


@functools.lru_cache(maxsize=512)
def plays_in_browsers(path: str, sig: tuple) -> bool:
    """Whether every browser plays the pictures and the sound of `path` as they are (H.264 with 8-bit 4:2:0 colour; AAC, MP3 or no sound).
    `sig`: the file's signature, so another file at the same path is looked at again."""
    said = subprocess.run([ffmpeg(), "-hide_banner", "-i", path], capture_output=True, text=True, errors="replace").stderr or ""
    video, audio = re.search(r"Video: (.*)", said), re.search(r"Audio: (\w+)", said)
    return bool(video and re.match(r"h264\b.*\byuvj?420p(?!\d)", video[1])) and (audio is None or audio[1] in ("aac", "mp3"))


def _gently() -> list[str]:
    """In front of an encode made while a person watches or edits: it takes only what the computer has left over."""
    nice = shutil.which("nice")
    return [nice, "-n", "10"] if nice else []


def trim(src: str, out: str, start=None, dur=None, *, fast=False, reverse=False, fps=None, volume=1.0) -> None:
    """Cut [start, start+dur) out of `src` into a seekable h264/aac mp4.

    `fast` is for the monitor: quicker at a few percent more bitrate, on half of the processor and behind everything else."""
    cmd = [*(_gently() if fast else []), ffmpeg(), "-y"]
    if start is not None and float(start) > 0:
        cmd += ["-ss", f"{float(start):.3f}"]
    if dur is not None:
        cmd += ["-t", f"{float(dur):.3f}"]
    cmd += ["-i", src]
    even = "crop=trunc(iw/2)*2:trunc(ih/2)*2:0:0"         # yuv420p cannot be encoded at an odd size
    cmd += ["-vf", f"{even},format=yuv420p,reverse", "-af", backwards(dur)] if reverse else ["-vf", even]     # after the trim: only the clip is buffered
    if volume != 1.0 and not reverse:
        cmd += ["-af", f"volume={max(0.0, float(volume)):g}"]
    if fps:
        cmd += ["-r", str(fps)]                          # parts to be joined must share one rate
    # A re-encode of a generation: libx264's own default (crf 23) would stack a second lossy pass on the first.
    cmd += ["-c:v", "libx264", "-crf", REENCODE_CRF, "-pix_fmt", "yuv420p"]
    if fast:
        cmd += ["-preset", "veryfast", *KEYFRAMES, "-threads", str(max(1, (os.cpu_count() or 2) // 2))]
    cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_RATE), "-ac", "2", "-movflags", "+faststart", out]
    run(cmd)


def last_frame(src: str, out_png: str, start=0.0, dur=None, fps=25.0, first=False, at_fraction=None) -> tuple[float, float]:
    """Write the last picture of [start, start+dur) of `src` as a PNG (the first one with `first`: a reversed clip ends where it began);
    -> (average brightness, a near-peak brightness), both 0 (black) .. 255.

    One frame before the window's end, not at it (a seek to the very end finds nothing), and never past the file's own end.
    `at_fraction` (0..1) takes the picture that far into the window instead (0.5: the middle one)."""
    end = float(start) + float(dur) if dur else None
    at = float(start) if first or end is None else max(float(start), end - 1.5 / (fps or 25.0))
    if at_fraction is not None and end is not None:
        at = min(at, float(start) + max(0.0, min(1.0, float(at_fraction))) * float(dur))
    have = duration(src)
    if have and not first:
        at = max(0.0, min(at, have - 2.0 / (fps or 25.0)))
    run([ffmpeg(), "-y", "-ss", f"{at:.3f}", "-i", src, "-frames:v", "1", "-vf", SQUARE, out_png])
    if not os.path.isfile(out_png) or os.path.getsize(out_png) == 0:
        raise ClipError("the clip has no picture at its end (is the window past the end of the render?)")
    return judge(out_png)


def judge(out_png: str) -> tuple[float, float]:
    """-> (average brightness, a near-peak brightness) of a picture file, both 0 (black) .. 255."""
    try:
        from PIL import Image, ImageStat
    except ImportError as exc:
        raise ClipError("Pillow is needed to judge the last frame and is not installed") from exc
    with Image.open(out_png) as im:
        gray = im.convert("L")
        mean = float(ImageStat.Stat(gray).mean[0])
        hist, seen, total = gray.histogram(), 0, gray.width * gray.height
        peak = 255
        for level, n in enumerate(hist):
            seen += n
            if seen >= 0.99 * total:
                peak = level
                break
    return mean, float(peak)


def has_audio(path: str) -> bool:
    """True when the file has a sound stream. ffprobe if there is one, else a probe run of ffmpeg."""
    probe = shutil.which("ffprobe")
    if probe:
        proc = subprocess.run([probe, "-v", "error", "-select_streams", "a", "-show_entries",
                               "stream=index", "-of", "csv=p=0", path], capture_output=True, text=True)
        return proc.returncode == 0 and bool(proc.stdout.strip())
    proc = subprocess.run([ffmpeg(), "-i", path], capture_output=True, text=True)
    return "Audio:" in (proc.stderr or "")


def duration(path: str, *, sound: bool = False) -> float | None:
    """Seconds of picture in `path` (of the whole file with `sound`, which needs no picture), or None when it has none (a window past the end of the source
    trims to a file with no streams at all) or ffprobe is not here to ask."""
    probe = shutil.which("ffprobe")
    if not probe:
        return None
    proc = subprocess.run([probe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                           "stream=index,duration:format=duration", "-of", "default=nw=1", path] if not sound else
                          [probe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1", path],
                          capture_output=True, text=True)
    if not sound and "index=" not in proc.stdout:                       # no picture, though there may be sound
        return 0.0 if proc.returncode == 0 else None
    for line in proc.stdout.split():
        try:
            return float(line.removeprefix("duration="))
        except ValueError:
            continue
    return _last_moment(probe, path, "a:0" if sound else "v:0") if proc.returncode == 0 else None


def _last_moment(probe: str, path: str, stream: str) -> float:
    """The end of a file that does not say how long it is (what a browser records as WebM), from the times of its packets. 0 for one without any, or a still picture."""
    said = subprocess.run([probe, "-v", "error", "-select_streams", stream, "-show_entries", "packet=pts_time,duration_time", "-of", "json", path],
                          capture_output=True, text=True).stdout
    times, longest = [], 0.0
    for packet in (json.loads(said or "{}").get("packets") or []):
        with contextlib.suppress(ValueError, KeyError):
            times.append(float(packet["pts_time"]))
        with contextlib.suppress(ValueError, KeyError):
            longest = max(longest, float(packet["duration_time"]))
    if len(times) < 2:                                       # nothing in it, or a still picture
        return 0.0
    return max(times) + (longest or (max(times) - min(times)) / (len(times) - 1))


def dimensions(path: str) -> tuple[int, int] | None:
    """(width, height) of the first video stream as it is shown (a phone's clip is stored lying down and turned by the player), or None."""
    probe = shutil.which("ffprobe")
    if not probe:
        return None
    proc = subprocess.run([probe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                           "stream=width,height,sample_aspect_ratio:stream_tags=rotate:stream_side_data=rotation", "-of", "json", path],
                          capture_output=True, text=True)
    try:
        stream = json.loads(proc.stdout)["streams"][0]
        w, h = square(int(stream["width"]), int(stream["height"]), stream.get("sample_aspect_ratio"))
        turns = [d["rotation"] for d in stream.get("side_data_list") or [] if "rotation" in d] or [(stream.get("tags") or {}).get("rotate") or 0]
        if round(float(turns[0])) % 180 == 90:
            w, h = h, w
        return (w, h) if w > 0 and h > 0 else None
    except (ValueError, KeyError, IndexError, TypeError):
        return None


def rate(path: str) -> float:
    """The first video stream's rate in frames a second; 0.0 when unreadable."""
    try:
        num, _, den = str(frame_rate(path)).partition("/")
        return float(num) / float(den or 1)
    except (ValueError, ZeroDivisionError):
        return 0.0


def frame_rate(path: str) -> str | None:
    """The first video stream's rate as ffprobe spells it ("25/1"), or None."""
    probe = shutil.which("ffprobe")
    if not probe:
        return None
    proc = subprocess.run([probe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                           "stream=r_frame_rate", "-of", "default=nw=1:nk=1", path],
                          capture_output=True, text=True)
    out = proc.stdout.strip()
    return out if out and out != "0/0" else None


def poster(src: str, out_jpg: str, height: int = 96) -> None:
    """One small still from the middle of `src`, for a thumbnail."""
    mid = (duration(src) or 0.0) / 2
    run([ffmpeg(), "-y", "-ss", f"{mid:.3f}", "-i", src, "-frames:v", "1", "-vf", f"{SQUARE},scale=-2:{int(height)}", "-q:v", "5", out_jpg])
    if not os.path.isfile(out_jpg) or os.path.getsize(out_jpg) == 0:
        with contextlib.suppress(OSError):
            os.remove(out_jpg)
        raise ClipError("the clip has no picture to take a still from")


def temp_file(name: str) -> str:
    base = comfy_dir("temp")
    if not base:
        raise ClipError("The temp folder is not available here, so nothing can be written for playback.")
    Path(base).mkdir(parents=True, exist_ok=True)
    return os.path.join(base, name)
