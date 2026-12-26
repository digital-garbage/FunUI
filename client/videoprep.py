"""Getting a picked reference video ready as the project's Video input card says: which frames, at what rate, how large.

It is done here, on the computer the app runs on, and the finished clip is what the run gets: the backend decodes no more than the
part that is used. The order is the usual one of video loaders: the rate first, then the first and last frames are dropped, then every Nth is
kept, then the cap; and for the picture the edges are cropped, then it is brought to the size. The clip keeps its length and its
sound: where frames are left out, the ones that stay are shown longer.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

from core import config, video_pipe
from shared.pictures import square

KEEP = 24                  # finished clips kept for the next run
LONGEST = 300              # seconds of the result: no model reads as much of one reference
_LOCK = threading.Lock()   # one at a time: the check and the run of one Generate ask for the same clip


def _info(path) -> dict:
    exe = shutil.which("ffprobe")
    if not exe:
        raise video_pipe.ClipError("ffprobe was not found: install ffmpeg to prepare reference videos.")
    out = subprocess.run([exe, "-v", "error", "-count_packets", "-show_entries",
                          "stream=codec_type,width,height,sample_aspect_ratio,avg_frame_rate,r_frame_rate,nb_read_packets,duration:stream_side_data=rotation", "-of", "json", str(path)],
                         capture_output=True, text=True)
    streams = (json.loads(out.stdout or "{}").get("streams") or []) if out.returncode == 0 else []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise video_pipe.ClipError(f"{Path(path).name} has no picture that can be read.")

    def rate(text):
        a, _, b = str(text or "").partition("/")
        try:
            return float(a) / float(b or 1)
        except (ValueError, ZeroDivisionError):
            return 0.0
    w, h = square(int(video["width"]), int(video["height"]), video.get("sample_aspect_ratio"))
    if any(abs(int(float(d.get("rotation", 0)))) % 180 == 90 for d in video.get("side_data_list") or []):
        w, h = h, w                                        # ffmpeg turns such a clip upright first
    return {"w": w, "h": h, "fps": rate(video.get("avg_frame_rate")) or rate(video.get("r_frame_rate")) or 24.0,
            "frames": int(video.get("nb_read_packets") or 0), "sound": any(s.get("codec_type") == "audio" for s in streams)}


def frames_kept(count: int, own: float, o: dict):
    """-> (the rate the frames are counted at, the first one kept, the one after the last, one in how many)."""
    rate = float(o.get("fps") or 0) or own
    total = count if rate == own else max(1, int(count / own * rate + 1e-6))
    first, end, nth = int(o.get("skip_first") or 0), total - int(o.get("cut_last") or 0), max(1, int(o.get("every_nth") or 1))
    if end <= first:
        raise video_pipe.ClipError(f"nothing is left of it: it has {total} frames at {rate:g} FPS, and {first} are skipped at the start and {total - end} cut at the end")
    if int(o.get("frame_cap") or 0) > 0:
        end = min(end, first + int(o["frame_cap"]) * nth)
    return rate, first, min(end, first + int(LONGEST * rate)), nth


def picture_size(w: int, h: int, o: dict):
    """-> (the crop as (width, height, x, y), the size of the result)."""
    left, right, top, bottom = (int(o.get(f"crop_{side}") or 0) / 100 for side in ("left", "right", "top", "bottom"))
    x, y = int(w * left), int(h * top)
    cw, ch = w - x - int(w * right), h - y - int(h * bottom)
    if cw < 2 or ch < 2:
        raise video_pipe.ClipError("the crop leaves no picture")
    tw, th = int(o.get("width") or 0), int(o.get("height") or 0)
    if bool(tw) != bool(th):                               # one side given: the other follows the shape
        tw, th = (tw, round(tw * ch / cw)) if tw else (round(th * cw / ch), th)
    step = max(2, int(o.get("multiple_of") or 1))          # the encoder needs even sides
    step += step % 2
    return (cw, ch, x, y), tuple(max(step, (v or own) // step * step) for v, own in ((tw, cw), (th, ch)))


def _filters(info: dict, o: dict):
    rate, first, end, nth = frames_kept(info["frames"], info["fps"], o)
    (cw, ch, x, y), (tw, th) = picture_size(info["w"], info["h"], o)
    picture = [f"fps={rate:.6f}", f"trim=start_frame={first}:end_frame={end}", "setpts=PTS-STARTPTS", f"scale={info['w']}:{info['h']}:flags=lanczos"]          # a clip of wide pixels in square ones first: nothing changes for any other
    if nth > 1:
        picture += [f"select='not(mod(n,{nth}))'", f"fps={rate / nth:.6f}"]
    if (cw, ch) != (info["w"], info["h"]):
        picture.append(f"crop={cw}:{ch}:{x}:{y}")
    fit = o.get("fit") if o.get("fit") in ("crop", "pad", "stretch") else "crop"
    if (tw, th) != (cw, ch):
        picture += {"stretch": [f"scale={tw}:{th}:flags=lanczos"],
                    "crop": [f"scale={tw}:{th}:force_original_aspect_ratio=increase:flags=lanczos", f"crop={tw}:{th}"],
                    "pad": [f"scale={tw}:{th}:force_original_aspect_ratio=decrease:flags=lanczos", f"pad={tw}:{th}:(ow-iw)/2:(oh-ih)/2"]}[fit]
    picture.append("setsar=1")
    return ",".join(picture), f"aresample=first_pts=0,atrim=start={first / rate:.6f}:end={end / rate:.6f},asetpts=PTS-STARTPTS"


def folder() -> Path:
    return Path(config.MEDIA_DIR).parent / "prepared"


def ready(path, options: dict) -> Path:
    """The clip as the settings want it (made once, then kept). Raises video_pipe.ClipError with what is wrong."""
    path = Path(path)
    stat = path.stat()
    key = hashlib.sha256(json.dumps([str(path), stat.st_mtime_ns, stat.st_size, options], sort_keys=True).encode()).hexdigest()[:32]
    where = folder()
    out = where / f"{key}.mp4"
    with _LOCK:
        if out.is_file():
            os.utime(out, ns=(time.time_ns(), out.stat().st_mtime_ns))          # used now; the changed time stays, what is known about the file is kept by it
            return out
        info = _info(path)
        picture, sound = _filters(info, options)
        where.mkdir(parents=True, exist_ok=True)
        part = out.with_suffix(".part")
        run = subprocess.run([video_pipe.ffmpeg(), "-y", "-v", "error", "-i", str(path), "-map", "0:v:0", "-vf", picture,
                              *(["-map", "0:a:0", "-af", sound, "-c:a", "aac", "-b:a", "256k"] if info["sound"] else []),
                              "-c:v", "libx264", "-preset", "fast", "-crf", "12", "-pix_fmt", "yuv420p", "-f", "mp4", str(part)],
                             stdin=subprocess.DEVNULL, capture_output=True, text=True)
        if run.returncode or not part.is_file():
            part.unlink(missing_ok=True)
            raise video_pipe.ClipError((run.stderr or "").strip()[-300:] or "ffmpeg could not write it")
        part.replace(out)
        for old in sorted(where.glob("*.mp4"), key=lambda f: max(f.stat().st_atime_ns, f.stat().st_mtime_ns), reverse=True)[KEEP:]:
            old.unlink(missing_ok=True)
        return out


def forget() -> None:
    """Every prepared copy goes; the next run that needs one makes it again."""
    with _LOCK:
        shutil.rmtree(folder(), ignore_errors=True)


FITS = ("crop", "pad", "stretch")       # how a picture of another shape is brought to the clip's


ALIGNS = {"center": (0.5, 0.5), "top": (0.5, 0.0), "bottom": (0.5, 1.0), "left": (0.0, 0.5), "right": (1.0, 0.5)}       # the part a crop keeps


def fitted(path, width: int, height: int, fit: str, align: str = "center") -> Path:
    """The picture at `path` brought to width x height: cropped to fill it (`align` says which part stays), shown whole between black bars,
    or stretched. A picture that already has that shape is returned as it is."""
    from PIL import Image, ImageOps
    from shared.pictures import shown_size, upright
    path = Path(path)
    with Image.open(path) as im:
        w, h = shown_size(im)
    if abs(w * height - h * width) <= 0.005 * h * width:
        return path
    fit = fit if fit in FITS else "crop"
    keeps = ALIGNS.get(align if fit == "crop" else "center", ALIGNS["center"])
    stat = path.stat()
    key = hashlib.sha256(json.dumps([str(path), stat.st_mtime_ns, stat.st_size, width, height, fit, keeps]).encode()).hexdigest()[:32]
    where = folder()
    out = where / f"{key}.png"
    with _LOCK:
        if out.is_file():
            os.utime(out, ns=(time.time_ns(), out.stat().st_mtime_ns))
            return out
        where.mkdir(parents=True, exist_ok=True)
        with Image.open(path) as im:
            im = upright(im).convert("RGB")
            if fit == "crop":
                made = ImageOps.fit(im, (width, height), Image.LANCZOS, centering=keeps)
            elif fit == "pad":
                made = ImageOps.pad(im, (width, height), Image.LANCZOS, color=(0, 0, 0))
            else:
                made = im.resize((width, height), Image.LANCZOS)
        part = out.with_suffix(".part")
        made.save(part, format="PNG")
        part.replace(out)
        for old in sorted(where.glob("*.png"), key=lambda f: max(f.stat().st_atime_ns, f.stat().st_mtime_ns), reverse=True)[KEEP:]:
            old.unlink(missing_ok=True)
        return out
