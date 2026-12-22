"""Stream a video file through a per-chunk function into a new file, keeping its sound.

Frames go through ffmpeg in small chunks (never the whole clip in RAM). Shared by the post-render
steps that rewrite a finished video (upscale, interpolate), which cannot import each other.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import uuid

from shared.video import COLOURS

CHUNK = 8                # frames per call, at most
CHUNK_PIXELS = 2_000_000   # ...and at most this many input pixels per call: a big upscale of 1080p is gigabytes per frame

FFMPEG_MISSING = "ffmpeg was not found on PATH: install it to preview, export or render clips."


class ClipError(Exception):
    """A clip cannot be used, with the sentence the person should read."""


def ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise ClipError(FFMPEG_MISSING)
    return path


def comfy_dir(kind: str) -> str | None:
    """The output or temp folder the app keeps, or None when none is set."""
    from . import config
    if config.LOCAL_DIRS.get(kind):
        return str(config.LOCAL_DIRS[kind])
    return None


def comfy_path(filename, subfolder="", kind="output", dir_of=None) -> str | None:
    """The file (filename, subfolder, kind), or None if the name does not
    resolve to a place under that folder."""
    if not isinstance(filename, str) or not filename:
        return None
    base = (dir_of or comfy_dir)("output" if kind != "temp" else "temp")
    if not base:
        return None
    base = os.path.realpath(base)
    full = os.path.realpath(os.path.join(base, subfolder if isinstance(subfolder, str) else "",
                                         os.path.basename(filename)))
    return full if os.path.commonpath((full, base)) == base else None


def probe(path):
    """-> (width, height, fps string, has sound)."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise ClipError("ffprobe was not found on PATH: install ffmpeg to upscale videos.")
    out = subprocess.run([ffprobe, "-v", "error", "-show_entries",
                          "stream=codec_type,width,height,r_frame_rate", "-of", "json", path],
                         capture_output=True, text=True)
    if out.returncode:
        raise ClipError(f"{os.path.basename(path)} could not be read: {out.stderr.strip()[-300:] or 'ffprobe failed'}")
    streams = json.loads(out.stdout).get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if not video:
        raise ClipError(f"no video stream in {os.path.basename(path)}")
    return (int(video["width"]), int(video["height"]), video.get("r_frame_rate") or "25",
            any(s.get("codec_type") == "audio" for s in streams))


def _read(stream, n):
    buf = bytearray()
    while len(buf) < n:
        part = stream.read(n - len(buf))
        if not part:
            break
        buf += part
    return bytes(buf)


def scaled_fps(fps, k):
    """"24/1" -> "48/1", "30000/1001" -> "60000/1001": the frame rate after every frame became k."""
    num, _, den = str(fps).partition("/")
    return f"{int(num) * k}/{den or 1}"


def _said(f) -> str:
    f.seek(0)
    return f.read().decode(errors="replace")


def stream_file(src, dst, upscale, interrupted=lambda: None, fps_factor=1, part=False):
    """Stream `src` through `upscale` ([B,H,W,3] float 0-1 -> same, larger, or more frames when `fps_factor` > 1)
    into `dst` (`part`: one piece of a longer video, made so that pieces put end to end as they are keep picture and sound together),
    played at `fps_factor` times the source's frame rate so the length and the sound stay in step.
    Returns the frames written. `interrupted()` raises to stop between chunks."""
    import numpy as np
    import torch
    w, h, fps, has_sound = probe(src)
    frame = w * h * 3
    chunk = max(1, min(CHUNK, CHUNK_PIXELS // max(1, w * h)))
    exe = ffmpeg()
    # The decoder's complaints go to a file, not away: ffmpeg exits 0 on a video that was cut short, and the only
    # sign is what it printed ("partial file"). Read after the last frame; a file avoids a full pipe stalling it.
    problems, complaints = tempfile.TemporaryFile(), tempfile.TemporaryFile()       # the decoder's and the encoder's
    dec = subprocess.Popen([exe, "-v", "error", "-i", src, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                           stdout=subprocess.PIPE, stderr=problems)
    enc, frames = None, 0
    try:
        while True:
            interrupted()
            raw = _read(dec.stdout, frame * chunk)
            n = len(raw) // frame
            if n == 0:
                break
            x = torch.from_numpy(np.frombuffer(raw[:n * frame], dtype=np.uint8)
                                 .reshape(n, h, w, 3).copy()).float() / 255.0
            y = (upscale(x).clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()
            if enc is None:
                oh, ow = y.shape[1], y.shape[2]
                cmd = [exe, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                       "-s", f"{ow}x{oh}", "-r", scaled_fps(fps, fps_factor), "-i", "-"]
                if has_sound:
                    cmd += ["-i", src, "-map", "0:v:0", "-map", "1:a:0", *(["-c:a", "pcm_s16le"] if part else ["-c:a", "aac", "-b:a", "192k"])]
                cmd += ["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-crf", "16", *(["-bf", "0"] if part else []),
                        "-pix_fmt", "yuv420p", *COLOURS, *(["-f", "mov"] if part else ["-movflags", "+faststart"]), dst]
                enc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=complaints)
            try:
                enc.stdin.write(y.tobytes())
            except BrokenPipeError:                        # the encoder died: its own message says why
                enc.wait()
                raise ClipError(f"ffmpeg could not encode the video: {_said(complaints)[-500:]}") from None
            frames += y.shape[0]
            tail = y[-1:]
        if enc is not None and fps_factor > 1 and not part:         # a piece of a longer video has a next piece to blend with. The last picture has no partner to blend with: hold it, so frames = source x factor and the length stays
            hold = np.repeat(tail, fps_factor - 1, axis=0)
            try:
                enc.stdin.write(hold.tobytes())
            except BrokenPipeError:
                enc.wait()
                raise ClipError(f"ffmpeg could not encode the video: {_said(complaints)[-500:]}") from None
            frames += hold.shape[0]
        dec.wait()
        problems.seek(0)
        said = problems.read().decode(errors="replace").strip()
        if dec.returncode or said:
            raise ClipError(f"{os.path.basename(src)} is damaged or cut short (read {frames} frame(s) before the problem): {said[-300:] or 'ffmpeg failed'}")
        if enc is None:
            raise ClipError(f"no frames could be read from {os.path.basename(src)}")
        interrupted()                                      # a stop that came during the last read is still a stop
        enc.stdin.close()
        if enc.wait() != 0:
            raise ClipError(f"ffmpeg could not encode the video: {_said(complaints)[-500:]}")
        interrupted()                                      # ... and one that came while the encoder flushed: the file is removed below
        problems.close()
        complaints.close()
        return frames
    except BaseException:
        problems.close()
        complaints.close()
        for p in (dec, enc):
            if p is not None and p.poll() is None:
                p.kill()
            if p is not None:
                p.wait()
                for pipe in (p.stdin, p.stdout, p.stderr):
                    try:
                        if pipe:
                            pipe.close()
                    except OSError:                        # a killed encoder's unflushed pipe
                        pass
        if os.path.exists(dst):
            os.remove(dst)
        raise
    finally:
        if dec.poll() is None:
            dec.kill()


def last_frame_name(video_file: str) -> str:
    """The lossless copy of a render's last picture, kept in the temp folder (Save Video writes it; the carry reads it)."""
    return "funui_last_" + os.path.splitext(os.path.basename(video_file))[0] + ".png"


def inherit_last_frame(old_file: str, new_file: str) -> None:
    """A file made from `old_file` (upscaled, interpolated) continues from the same picture: the one the sampler made, taken before
    this step touched it. The copy is under the new file's name so the carry finds it. Nothing to inherit, or no temp folder: nothing happens."""
    try:
        folder = comfy_dir("temp")
        src = os.path.join(folder or "", last_frame_name(old_file))
        if folder and os.path.isfile(src):
            shutil.copyfile(src, os.path.join(folder, last_frame_name(new_file)))
    except OSError:
        pass


def raw_name(video_file: str) -> str:
    return "funui_raw_" + os.path.splitext(os.path.basename(video_file))[0] + ".json"


def inherit_raw(old: dict, new_file: str) -> None:
    """A file made from `old` ({filename, subfolder, type}: upscaled, interpolated) remembers which file holds the frames exactly as the
    sampler made them, taken before any upscale or interpolation, so a following shot can continue from those. The note is kept
    under the new file's name in the temp folder. Nothing to note, or no temp folder: nothing happens."""
    try:
        folder = comfy_dir("temp")
        if folder:
            with open(os.path.join(folder, raw_name(new_file)), "w", encoding="utf-8") as fh:
                json.dump(raw_of(old), fh)
    except OSError:
        pass


def was_changed(media: dict) -> bool:
    """True when `media` was made from another file (upscaled, interpolated): a note says where the original frames were."""
    folder = comfy_dir("temp")
    return bool(folder and os.path.isfile(os.path.join(folder, raw_name(media.get("filename") or ""))))


def raw_of(media: dict) -> dict:
    """-> {filename, subfolder, type} of the file holding the frames as generated (before upscale and interpolation) for the render
    `media`: the render itself when it was never changed, or when the original is gone."""
    here = {"filename": media.get("filename"), "subfolder": media.get("subfolder") or "", "type": media.get("type") or "output"}
    try:
        folder = comfy_dir("temp")
        with open(os.path.join(folder or "", raw_name(here["filename"] or "")), encoding="utf-8") as fh:
            note = json.load(fh)
        path = comfy_path(note.get("filename"), note.get("subfolder") or "", note.get("type") or "output", comfy_dir)
        if path and os.path.isfile(path):
            return {"filename": note["filename"], "subfolder": note.get("subfolder") or "", "type": note.get("type") or "output"}
    except (OSError, ValueError, AttributeError, TypeError):
        pass
    return here


def free_name(out_dir, filename, model):
    """A name for a file made from `filename` (upscaled, interpolated) that no file has had before. A number alone would be
    handed out again once the earlier file is deleted, and the page and the browser know a video by its name: they would
    show the deleted one. The random part makes the name this file's alone."""
    def short(text, limit):                     # a disk takes 255 bytes for a name; a file made from a file made from a file only grows
        return text.encode("utf-8")[:limit].decode("utf-8", "ignore")
    stem = short(os.path.splitext(os.path.basename(filename))[0], 120)
    tag = short(os.path.splitext(os.path.basename(model))[0], 60)
    name = f"{stem}_{tag}_{uuid.uuid4().hex[:8]}.mp4"
    while os.path.exists(os.path.join(out_dir, name)):
        name = f"{stem}_{tag}_{uuid.uuid4().hex[:8]}.mp4"
    return name


def parts_name(video_file: str) -> str:
    return "funui_parts_" + os.path.splitext(os.path.basename(video_file))[0] + ".json"


def note_parts(video_file: str, shas: list) -> None:
    """A video made of pieces the backend still holds remembers them (under its name in the temp folder), so a tool can work on the pieces
    where they are instead of sending the whole video again. Nothing to note, or no temp folder: nothing happens."""
    try:
        folder = comfy_dir("temp")
        if folder and shas:
            with open(os.path.join(folder, parts_name(video_file)), "w", encoding="utf-8") as fh:
                json.dump(list(shas), fh)
    except OSError:
        pass


def parts_of(video_file: str) -> list:
    """The pieces `note_parts` kept for this file ([] when there are none)."""
    try:
        folder = comfy_dir("temp")
        with open(os.path.join(folder or "", parts_name(video_file)), encoding="utf-8") as fh:
            got = json.load(fh)
        return [x for x in got if isinstance(x, str)] if isinstance(got, list) else []
    except (OSError, ValueError):
        return []


def join_files(files: list, dest, folder) -> None:
    """Pieces of one video put end to end as they are (no re-encoding of the picture), into the MP4 `dest`. The pieces carry their sound as plain
    samples, so they join without a gap or an overlap, and the sound is turned into AAC once, over the whole: one start, one clock for picture
    and sound. Raises ClipError when ffmpeg refuses."""
    token = uuid.uuid4().hex[:8]
    listing = os.path.join(str(folder), f".join-{token}.txt")
    whole = os.path.join(str(folder), f".join-{token}.mov")
    try:
        with open(listing, "w", encoding="utf-8") as fh:
            fh.write("".join("file '" + os.path.abspath(str(f)).replace("'", "'\\''") + "'\n" for f in files))
        first = subprocess.run([ffmpeg(), "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", listing, "-c", "copy", "-f", "mov", whole],
                               capture_output=True)
        if first.returncode != 0 or not os.path.isfile(whole):
            raise ClipError("the pieces of the video could not be joined here: " + first.stderr.decode(errors="replace")[-300:])
        done = subprocess.run([ffmpeg(), "-loglevel", "error", "-y", "-i", whole, "-map", "0:v:0", "-c:v", "copy", "-map", "0:a:0?", "-c:a", "aac",
                               "-b:a", "192k", "-movflags", "+faststart", "-f", "mp4", str(dest)], capture_output=True)
        if done.returncode != 0 or not os.path.isfile(str(dest)):
            raise ClipError("the video could not be finished here: " + done.stderr.decode(errors="replace")[-300:])
    finally:
        for f in (listing, whole):
            try:
                os.remove(f)
            except OSError:
                pass
