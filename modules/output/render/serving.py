"""Playing a clip in the browser: serving the file, and the clips that play backwards.

Two rules this layer exists to keep (each cost a release in v4):

* ffmpeg never runs on the event loop. the backend has ONE loop for generation, every playing
  video stream and the editor API; a seconds-long encode inline stalls all of them.
* A media URL serves the same bytes for as long as it exists. A file that cannot be served
  correctly YET (still being written) answers 503 so the player retries; one that cannot be
  made playable (remux failed) answers 502, rate-limited, and is NEVER served raw -- raw
  moov-at-end video fails every deep seek and the player's retries fail the same way forever.
"""

from __future__ import annotations

from ..._core import log_policy

import array
import asyncio
import hashlib
import mimetypes
import os
import subprocess
import sys
import threading
import time
from collections import OrderedDict

from ..._core import log, media, projects, video_pipe
from . import effects, files

try:
    from aiohttp import web
except Exception:                                  # noqa: BLE001 -- tests without aiohttp
    web = None

RETRY_AFTER = {"Retry-After": "2"}
REMUX_RETRY_SEC = 30.0
CACHE_MAX = 400                      # files kept for playback; the oldest are deleted past this


class _Cache(OrderedDict):
    """key -> (signature, path); evicts (and deletes the file of) the oldest past CACHE_MAX."""

    def put(self, key, value):
        self[key] = value
        self.move_to_end(key)
        while len(self) > CACHE_MAX:
            _, (_sig, path) = self.popitem(last=False)
            try:
                os.remove(path)
            except OSError:
                pass


_remuxed = _Cache()                  # source path -> (signature, faststart copy)
_remux_failed: dict = {}             # source path -> (signature, monotonic time)
_segments = _Cache()                 # segment key -> (None, path)
_locks: dict = {}


def _lock(key):
    return _locks.setdefault(key, asyncio.Lock())


def _unavailable(reason):
    return web.HTTPServiceUnavailable(reason=reason, headers=RETRY_AFTER)


async def playable(path: str) -> str:
    """`path`, or a seek-safe copy of it. See the module docstring for the 503/502 rules."""
    if not files.is_isobmff(path):
        return path
    try:
        sig = files.signature(path)
    except OSError:
        return path                                  # the caller re-checks existence: a definitive 404
    hit = _remuxed.get(path)
    if hit and hit[0] == sig and os.path.isfile(hit[1]):
        return hit[1]
    async with _lock(path):
        try:
            sig = files.signature(path)
        except OSError:
            return path
        hit = _remuxed.get(path)
        if hit and hit[0] == sig and os.path.isfile(hit[1]):
            return hit[1]
        where = files.moov_position(path)
        if where == "front":
            return path
        if where == "none":
            raise _unavailable("Video file is still being written.")
        failed = _remux_failed.get(path)
        if failed and failed[0] == sig and time.monotonic() - failed[1] < REMUX_RETRY_SEC:
            raise web.HTTPBadGateway(reason="Video could not be prepared for playback (remux failed).")
        digest = hashlib.md5(f"{path}|{sig[0]}|{sig[1]}".encode()).hexdigest()[:16]
        try:
            out = files.temp_file(f"funui_faststart_{digest}{os.path.splitext(path)[1].lower()}")
        except files.ClipError:
            raise web.HTTPServiceUnavailable(reason="Temp directory unavailable.", headers={"Retry-After": "5"})
        error = None
        try:
            await asyncio.to_thread(files.remux_faststart, path, out)
            ok = os.path.getsize(out) > 0 and files.moov_position(out) == "front"
        except Exception as exc:                     # noqa: BLE001
            ok, error = False, exc
        try:
            unchanged = files.signature(path) == sig
        except OSError:
            unchanged = False                        # deleted under us: the retry 404s definitively
        if ok and unchanged:
            _remuxed.put(path, (sig, out))
            _remux_failed.pop(path, None)
            return out
        try:
            os.remove(out)
        except OSError:
            pass
        if not unchanged:
            raise _unavailable("Video file is still being written.")      # rewritten under the remux
        _remux_failed[path] = (sig, time.monotonic())
        from ..._core import log
        log.warning("FunUI Render", f"could not prepare {os.path.basename(path)} for playback: {error}")
        raise web.HTTPBadGateway(reason="Video could not be prepared for playback (remux failed).")


async def for_player(path: str) -> str:
    """The file the monitor plays for a render: the render itself wherever browsers can play it (no encode, whatever window of it is
    shown), else one H.264 copy of the whole of it, made once."""
    try:
        sig = files.signature(path)
        if files.is_isobmff(path) and files.moov_position(path) == "none":
            raise _unavailable("Video file is still being written.")
        if await asyncio.to_thread(files.plays_in_browsers, path, sig):
            return await playable(path)
        key = ("h264", path)
        async with _lock(key):
            hit = _remuxed.get(key)
            if not (hit and hit[0] == sig and os.path.isfile(hit[1])):
                out = files.temp_file("funui_preview_" + hashlib.md5(f"{path}|{sig[0]}|{sig[1]}".encode()).hexdigest()[:16] + ".mp4")
                await asyncio.to_thread(files.trim, path, out, fast=True)
                hit = (sig, out)
                _remuxed.put(key, hit)
            return hit[1]
    except OSError:
        raise web.HTTPNotFound()
    except files.ClipError as exc:
        raise web.HTTPBadGateway(reason=str(exc).splitlines()[-1][:120] if str(exc) else "The video could not be prepared for playback.")


def cache_headers(q, seconds: int) -> dict:
    """How long a browser may keep an answer without asking again.

    A render is addressed by its file name, and a name can come to mean another video (its folder was emptied and
    a saver started numbering again). So the browser asks every time, and an unchanged file costs one short "not modified"
    answer. Only an address that also names the run that made the video (`v`) is kept for `seconds`."""
    return {"Cache-Control": f"private, max-age={int(seconds)}" if q.get("v") else "private, no-cache"}


def saved_name(identity, ext="") -> str:
    """What the browser's own "Save video as" calls the file: a hash of which video it is, never the numbered name it was saved under.
    The same video always gets the same name, so saving it twice overwrites or asks instead of piling up copies."""
    return hashlib.sha1(str(identity).encode()).hexdigest()[:12] + (ext or os.path.splitext(str(identity))[1] or ".mp4")


async def result(request) -> "web.StreamResponse":
    """GET/HEAD a render by (filename, subfolder, type), or a video of the media bin by its id (`bin`), seekable and Range-served.
    `play`: for the monitor, in a format every browser plays."""
    q = request.query
    if q.get("bin"):
        path = str((media.path_for(q["bin"]) if media.is_id(q["bin"]) else None) or "")
    else:
        path = files.comfy_path(q.get("filename", ""), q.get("subfolder", ""), q.get("type", "output"))
    if not path or not os.path.isfile(path):
        raise web.HTTPNotFound()
    if request.method == "HEAD":
        # Mirrors GET's mid-write gate: the player HEAD-probes after a media error to tell
        # "still being written" (show "processing") from a dead file, so it must not lie 200.
        if files.is_isobmff(path) and files.moov_position(path) == "none":
            raise _unavailable("Video file is still being written.")
        return web.Response()
    ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
    name = saved_name(path)
    if ctype.startswith("video/"):
        path = await (for_player if q.get("play") else playable)(path)
        ctype = mimetypes.guess_type(path)[0] or ctype                 # a copy made for the monitor is an MP4, whatever the file was
    return web.FileResponse(path, headers={"Content-Type": ctype, **cache_headers(q, 3600),
                                           "Content-Disposition": f'inline; filename="{name}"'})


async def poster(request) -> "web.StreamResponse":
    """GET a small still of a render, made once and kept in the temp folder."""
    q = request.query
    path = files.comfy_path(q.get("filename", ""), q.get("subfolder", ""), q.get("type", "output"))
    if not path or not os.path.isfile(path):
        raise web.HTTPNotFound()
    try:
        sig = files.signature(path)
        out = files.temp_file("funui_poster_" + hashlib.md5(f"{path}|{sig[0]}|{sig[1]}".encode()).hexdigest()[:16] + ".jpg")
        if not os.path.isfile(out):
            async with _lock(out):
                if not os.path.isfile(out):
                    await asyncio.to_thread(files.poster, path, out)
    except OSError:
        raise web.HTTPNotFound()
    except files.ClipError as exc:
        raise web.HTTPBadGateway(reason=str(exc).splitlines()[-1][:120] if str(exc) else "no still")
    return web.FileResponse(out, headers={"Content-Type": "image/jpeg", **cache_headers(q, 86400)})


def gone(media_list) -> dict:
    """Which of these renders ({filename, subfolder, type}) have no file any more: {"known": bool, "gone": [indices]}.

    Renders live in the temp folder, which is emptied when the server starts. A project still naming them would show
    clips that cannot play, so the app asks here and forgets the ones that are gone. `known` False: the folders
    cannot be asked, so nothing may be concluded."""
    if not (files.comfy_dir("temp") and files.comfy_dir("output")):
        return {"known": False, "gone": []}
    out = []
    for i, m in enumerate(media_list if isinstance(media_list, list) else []):
        if not isinstance(m, dict):
            continue
        path = files.comfy_path(m.get("filename"), m.get("subfolder") or "", m.get("type") or "output")
        if not path or not os.path.isfile(path):
            out.append(i)
    return {"known": True, "gone": out}


# --- clips that play backwards --------------------------------------------------


PEAK_RATE = 50                                   # loudest value of each 20 ms: enough for the widest zoom
_PEAKS: dict = {}
_PEAKING = threading.Semaphore(2)                # a long cut asks for every clip at once


def peaks(q) -> dict:
    """The outline of a file's sound for the timeline: {"rate", "peaks": 0..255}. `q` names a media-bin file (`bin`) or a render
    (`filename`, `subfolder`, `type`). A file that is gone or silent has none."""
    none = {"rate": PEAK_RATE, "peaks": []}
    if q.get("bin"):
        found = media.path_for(q["bin"]) if media.is_id(q["bin"]) else None
        path = str(found) if found else None
    else:
        path = files.comfy_path(q.get("filename"), q.get("subfolder") or "", q.get("type") or "output")
    if not path or not os.path.isfile(path) or files.is_picture(path):
        return none
    stat = os.stat(path)
    key = (path, stat.st_size, stat.st_mtime_ns)
    with _PEAKING:
        if key not in _PEAKS:
            try:
                found = subprocess.run([files.ffmpeg(), "-v", "error", "-i", path, "-t", "7200", "-vn", "-af", "aresample=first_pts=0", "-ac", "1", "-ar", "8000", "-f", "s16le", "-"],
                                       capture_output=True, timeout=300)
            except (OSError, subprocess.SubprocessError, files.ClipError):
                return none
            samples = array.array("h")
            samples.frombytes(found.stdout[:len(found.stdout) // 2 * 2])
            if sys.byteorder == "big":
                samples.byteswap()
            step = 8000 // PEAK_RATE
            out = [min(255, max(max(part), -min(part)) * 255 // 32767) for part in (samples[i:i + step] for i in range(0, len(samples), step))]
            while len(_PEAKS) >= 64:
                _PEAKS.pop(next(iter(_PEAKS)))
            _PEAKS[key] = out
        return {"rate": PEAK_RATE, "peaks": _PEAKS[key]}


def scene_clip(project, scene_id: str, render: dict | None = None, window: dict | None = None) -> dict:
    """The window of its render that a scene shows: the same one the export uses.

    `window` ({dur, src_in} from the URL) wins over the saved project: the editor autosaves
    seconds after a trim, and a segment is cached for an hour under its URL, so the bytes
    must follow what the URL says, never a project that has not caught up. A scene the saved
    project does not hold yet is answered from `render` and `window` alone."""
    scene = next((s for s in project.scenes if s.id == scene_id), None)
    window = window or {}
    if scene is None and render is not None and (window.get("dur") or 0) > 0:
        scene = projects.Scene(id=scene_id)
    if scene is None or scene.excluded:
        raise KeyError(f"scene {scene_id}")
    render = render if render is not None else (project.scene_renders.get(scene_id) or {})
    media = render.get("media") if isinstance(render.get("media"), dict) else {}
    if not media.get("filename"):
        raise KeyError(f"no render for {scene_id}")
    fps = float(scene.eff_fps(project) or 25)
    dur = float(scene.source_dur) if scene.source_dur is not None else scene.eff_frames(project) / fps
    src_in = float(scene.source_in or 0)
    if window.get("dur") is not None and window["dur"] > 0:
        dur = window["dur"]
    if window.get("src_in") is not None and window["src_in"] >= 0:
        src_in = window["src_in"]
    return {"filename": media["filename"], "subfolder": media.get("subfolder") or "",
            "type": media.get("type") or "output",
            "in": src_in + _f(render.get("inSec")), "dur": dur, "fps": fps}


def _f(value, default=0.0):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return default if v != v else v


def query_window(q) -> dict:
    """The trim the player asked for; a missing or junk value reads as "use the project's"."""
    def num(key):
        try:
            v = float(q.get(key))
        except (TypeError, ValueError):
            return None
        return v if v == v and v not in (float("inf"), float("-inf")) else None
    return {"dur": num("dur"), "src_in": num("src_in")}


def query_render(q) -> dict | None:
    """A render named in the query string overrides the scene's saved one (a clip just made)."""
    if not q.get("filename"):
        return None
    return {"inSec": _f(q.get("render_in")),
            "media": {"filename": q["filename"], "subfolder": q.get("subfolder") or "",
                      "type": q.get("type") or "output"}}


def bin_clip(q) -> dict | None:
    """A video of the media bin, named by its id, with its window in the query (the monitor asks for one that plays backwards)."""
    window = query_window(q)
    if not q.get("bin") or not (window["dur"] or 0) > 0:
        return None
    return {"bin_media_ref": q["bin"], "filename": q["bin"], "subfolder": "", "type": "bin",
            "in": max(0.0, window["src_in"] or 0.0), "dur": window["dur"]}


def ghost_clip(q) -> dict | None:
    """A removed scene whose clip still previews has no scene: the whole window is in the query."""
    if not q.get("filename") or q.get("dur") is None:
        return None
    try:
        start, dur = float(q.get("render_in") or 0) + float(q.get("src_in") or 0), float(q["dur"])
    except (TypeError, ValueError):
        return None
    if start != start or dur != dur:
        return None
    return {"filename": q["filename"], "subfolder": q.get("subfolder") or "",
            "type": q.get("type") or "output", "in": start, "dur": dur}


DARK_MEAN, DARK_PEAK = 20.0, 70.0     # a fade-out is dark AND flat: a night scene with a lit window has a bright few percent
_frames: dict = {}                   # what a window's last frame was saved as: key -> (media id, brightness)


def as_generated(clip: dict) -> tuple:
    """-> (the file holding the clip's frames as generated, before look, watermark, upscale and interpolation; whether it is that file):
    the clip's own file when it was never changed, or when the original is gone."""
    here = {"filename": clip["filename"], "subfolder": clip["subfolder"], "type": clip["type"]}
    original = video_pipe.raw_of(here)
    src = files.comfy_path(original["filename"], original["subfolder"], original["type"])
    if src and os.path.isfile(src) and (original != here or not video_pipe.was_changed(here)):
        return src, True
    return files.clip_path(clip), False


def last_frame(project, scene_id: str, render: dict | None = None, window: dict | None = None, first: bool = False, at_fraction=None) -> dict:
    """The last picture of a scene's render, saved in the media bin: {media_id, brightness, dark}.

    Dark means the clip ends in a fade to black -- starting the next shot from it gives a black start
    (v4's i2i lesson), so the caller may refuse it. The same window answers from the bin it saved to."""
    from ..._core import media
    clip = scene_clip(project, scene_id, render, window)       # a render just made, and the trim the page shows, win over the saved project
    src, raw = as_generated(clip)
    sig = files.signature(src)
    key = (clip["filename"], clip["subfolder"], clip["type"], clip["in"], clip["dur"], first, at_fraction, sig)
    hit = _frames.get(key)
    if hit and media.path_for(hit[0]):
        return {"media_id": hit[0], "brightness": hit[1], "dark": hit[1] < DARK_MEAN and hit[2] < DARK_PEAK}
    out = files.temp_file(f"funui_last_{projects.safe_part(project.id)[:8]}_{projects.safe_part(scene_id)}_{int(time.time() * 1000)}.png")
    try:
        brightness, peak = files.last_frame(src, out, clip["in"], clip["dur"], native_fps(src, clip["fps"]) if raw else clip["fps"], first, at_fraction)
        with open(out, "rb") as fh:
            entry = media.save_scratch(f"last_frame_{projects.safe_part(scene_id)[:12]}.png", fh.read(), os.path.dirname(out))      # a working file in the temp folder, not an upload in the bin
    finally:
        try:
            os.remove(out)
        except OSError:
            pass
    log_policy.detail(log, "Continuity", f"took the last frame of scene {projects.safe_part(scene_id)[:40]} -> {entry['filename']} (brightness {brightness:.0f})")
    _frames[key] = (entry["id"], brightness, peak)
    return {"media_id": entry["id"], "brightness": brightness, "dark": brightness < DARK_MEAN and peak < DARK_PEAK}


MAX_TAIL_FRAMES = 1000


def native_fps(path: str, fallback: float) -> float:
    """The frame rate the file was generated at (a/b as ffprobe spells it), or `fallback` when it cannot be read."""
    text = files.frame_rate(path) or ""
    try:
        top, _, bottom = text.partition("/")
        rate = float(top) / float(bottom or 1)
    except (ValueError, ZeroDivisionError):
        return fallback
    return rate if rate > 0 else fallback


def tail(project, scene_id: str, render: dict | None = None, window: dict | None = None, reverse: bool = False,
         frames: int = 49, video: bool = True, audio: bool = False, *, at_fps: int | None = None, mute_video: bool = False) -> dict:
    """The end of a scene's render as a working file for the next shot: {video_id, sound, audio_id, frames, fps, raw, notes}.

    The last `frames` pictures are cut from the file holding them as generated (before any look, watermark, upscale or interpolation, when
    that file is still there), counted at that file's own frame rate, never the interpolated one. `video`: the pictures with their sound.
    `audio`: their sound alone. A reversed clip ends on the render's first pictures, so those are taken and played backwards."""
    from ..._core import media
    clip = scene_clip(project, scene_id, render, window)
    src, raw = as_generated(clip)
    notes = [] if raw else ["The file as generated is gone, so the end of the finished video was used."]
    if files.is_picture(src):
        raise files.ClipError("The clip before it is a picture, so there is no video to take the end of.")
    fps = native_fps(src, float(clip["fps"] or 25.0)) if raw else float(clip["fps"] or 25.0)      # a finished file may hold more frames per second than were generated
    fps = at_fps or fps
    frames = max(1, min(int(frames), MAX_TAIL_FRAMES))
    have = files.duration(src) or 0.0
    begin = max(0.0, float(clip["in"]))
    end = min(begin + float(clip["dur"] or 0), have) if have else begin + float(clip["dur"] or 0)
    if end - begin < 1.0 / fps:
        raise files.ClipError("The clip before it has no pictures in its window (is the window past the end of the render?).")
    span = min(frames / fps, end - begin)
    start = begin if reverse else end - span
    count = max(1, round(span * fps))
    has_sound = files.has_audio(src)
    out = {"video_id": None, "audio_id": None, "sound": False, "frames": count, "fps": fps, "raw": raw, "notes": notes}
    if audio and not has_sound:
        notes.append("The clip before it has no sound to carry.")
    stem = projects.safe_part(scene_id)[:12]
    base = ["-y", "-ss", f"{start:.4f}", "-t", f"{span:.4f}", "-i", src]
    if video:
        dst = files.temp_file(f"funui_tail_{stem}_{int(time.time() * 1000)}.mp4")
        cmd = [files.ffmpeg(), *base, "-frames:v", str(count), "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", "-r", f"{fps:.4f}"]
        video_sound = has_sound and not mute_video
        filters = (["reverse"] if reverse else []) + ([f"fps={at_fps}"] if at_fps else [])
        if filters:
            cmd += ["-vf", ",".join(filters)]
        if video_sound and reverse:
            cmd += ["-af", files.backwards(span)]
        cmd += (["-c:a", "aac", "-b:a", "192k"] if video_sound else ["-an"]) + ["-movflags", "+faststart", dst]
        _carry_file(media, files, cmd, dst, f"tail_{stem}.mp4", out, "video_id")
        out["sound"] = video_sound and files.has_audio(str(media.path_for(out["video_id"])))      # the sound may end before this part starts
    if audio and has_sound:
        dst = files.temp_file(f"funui_tail_{stem}_{int(time.time() * 1000)}.wav")
        cmd = [files.ffmpeg(), *base, "-vn"] + ["-af", files.backwards(span) if reverse else files.IN_PLACE] + ["-c:a", "pcm_s16le", dst]
        _carry_file(media, files, cmd, dst, f"tail_{stem}.wav", out, "audio_id")
    log_policy.detail(log, "Continuity", f"took the last {count} frame(s) ({span:.2f} s at {fps:g} fps) of scene {stem} from {'the file as generated' if raw else 'the render'}"
             + (", with sound" if out["video_id"] and out["sound"] else "") + (", sound alone" if out["audio_id"] else ""))
    return out


def _carry_file(media, files, cmd, dst, name, out, key):
    try:
        files.run(cmd)
        with open(dst, "rb") as fh:
            data = fh.read()
        if key == "audio_id" and len(data) <= 128:              # a WAV header and no samples
            out["notes"].append("The sound of the clip before it ends too early to carry.")
            return
        out[key] = media.save_scratch(name, data, os.path.dirname(dst))["id"]
    finally:
        try:
            os.remove(dst)
        except OSError:
            pass


async def segment(request, project) -> "web.StreamResponse":
    """A clip played backwards, which no browser can do by itself: its window, cut and turned round."""
    q = request.query
    scene_id = request.match_info["scene_id"]
    try:
        clip = bin_clip(q) or scene_clip(project, scene_id, query_render(q), query_window(q))
    except KeyError as exc:
        clip = ghost_clip(q)
        if clip is None:
            return web.json_response({"detail": f"No render for this scene ({exc})."}, status=404)
    try:
        src = files.clip_path(clip)
        sig = files.signature(src)
    except files.ClipError as exc:
        return web.json_response({"detail": str(exc)}, status=400)
    except OSError as exc:
        return web.json_response({"detail": str(exc)}, status=503)
    if files.is_isobmff(src) and files.moov_position(src) == "none":
        return web.json_response({"detail": "Source video is still being written."}, status=503, headers=RETRY_AFTER)
    refusal = effects.reverse_refusal(clip.get("dur"), files.rate(src) or clip.get("fps") or 24, files.dimensions(src))          # the file's own frames are what is held
    if refusal:
        return web.json_response({"detail": refusal}, status=400)
    # Everything that changes the bytes is in the key (the source's signature too: a clip
    # re-rendered at the same path must not keep serving the old encode).
    key = (f"{project.id}:{scene_id}:{clip['filename']}:{clip['subfolder']}:{clip['type']}:"
           f"{clip['in']}:{clip['dur']}:{sig[0]}:{sig[1]}")
    async with _lock(key):
        headers = {**cache_headers(q, 3600),
                   "Content-Disposition": f'inline; filename="{saved_name(key, ".mp4")}"'}
        hit = _segments.get(key)
        if hit and os.path.isfile(hit[1]):
            return web.FileResponse(hit[1], headers=headers)
        try:
            out = files.temp_file(f"funui_preview_{projects.safe_part(project.id)[:8]}_"
                                  f"{projects.safe_part(scene_id)}_{int(time.time() * 1000)}.mp4")
            await asyncio.to_thread(files.trim, src, out, clip.get("in"), clip.get("dur"),
                                    fast=True, reverse=True)
            got = files.duration(out)
            if got is not None and got <= 0:           # a window past the end trims to a file with no picture
                os.remove(out)
                return web.json_response({"detail": "This clip's window starts past the end of its render: "
                                                    "generate it again."}, status=400)
        except files.ClipError as exc:         # ffmpeg itself failed: not "still being written", so not a retry
            return web.json_response({"detail": str(exc)}, status=502)
        _segments.put(key, (None, out))
    return web.FileResponse(out, headers=headers)
