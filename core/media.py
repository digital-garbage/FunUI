"""Media: files the user brought in, rather than something a run produced.

A reference image, an imported clip -- anything meant to feed INTO a
generation instead of coming out of one. Files live under config.MEDIA_DIR as
<id><ext>; a sibling index.json records the display name, kind, size and
timestamp. Pure file/JSON I/O, same shape as projects.py, deliberately not
importing it: a media id and a project id look alike but mean different
things, and a store that borrowed the other's helpers would make that
harder to see, not easier.
"""

from __future__ import annotations

import json
import mimetypes
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

from . import config
from .temp_files import WORKING

#: Guards the index's read-modify-write. Nothing in save_upload/delete awaits,
#: so on today's single request per event-loop-turn this is never contended --
#: but that safety is an accident of the call path, not something the index
#: itself enforces, and the first `asyncio.to_thread` wrapped around a big
#: upload (core/routes.py already does this for other slow I/O) turns two
#: concurrent writers into a lost update or a crash on the shared tmp file.


class _IndexLock:
    """One change of the media list at a time: among this program's threads, and among FunUI programs open on the same folder.
    Re-entered by the list made again from the files."""

    def __init__(self):
        self.threads, self.depth, self.file = threading.RLock(), 0, None

    def __enter__(self):
        self.threads.acquire()
        self.depth += 1
        if self.depth == 1:
            try:
                import fcntl
                self.file = open(_dir() / ".index.lock", "a")
                fcntl.flock(self.file, fcntl.LOCK_EX)
            except (ImportError, OSError):          # Windows, or a folder without locks: this program's own threads still wait for each other
                pass

    def __exit__(self, *_exc):
        self.depth -= 1
        if self.depth == 0 and self.file is not None:
            self.file.close()                       # closing lets go of it
            self.file = None
        self.threads.release()


_LOCK = _IndexLock()

_ID = re.compile(r"\A[0-9a-f]{12}\Z")

#: What a finished render was called before the bin kept exports apart: a code, never a name a person gave.
_EXPORT_NAME = re.compile(r"\A([0-9a-f]{12})\.(mp4|m4a)\Z")

#: What a name is allowed to become on disk. Not a sanitiser: a name that
#: merely survives cleaning can still be "..", so path safety comes from the
#: generated id, never from this.
MAX_NAME = 120

_IMAGE_EXT = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff"})
_VIDEO_EXT = frozenset({".mp4", ".webm", ".mov", ".mkv", ".avi"})
_AUDIO_EXT = frozenset({".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".opus", ".weba"})

#: What core will accept onto disk at all. A media route is a place a browser
#: can send arbitrary bytes; this is the refusal, not a UI hint -- anything
#: not on this list is rejected before it reaches a filename.
ALLOWED_EXT = _IMAGE_EXT | _VIDEO_EXT | _AUDIO_EXT

#: The biggest file the media store takes (100 MB). FunUI's own check: the web server's body limit is higher.
MAX_BYTES = 100 * 1024 * 1024


def is_id(value) -> bool:
    return isinstance(value, str) and bool(_ID.match(value))


def _kind(ext: str) -> str:
    if ext in _IMAGE_EXT:
        return "image"
    if ext in _VIDEO_EXT:
        return "video"
    if ext in _AUDIO_EXT:
        return "audio"
    return "other"


def _dir():
    config.MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    return config.MEDIA_DIR


def _index_path() -> Path:
    return _dir() / "index.json"


def _rebuild_index() -> list[dict]:
    """The list as the files in the folder say it: what the bin holds when its index is gone or cannot be read (names are the files' own, notes are lost).
    A file with nothing in it, or one written in the last few seconds (an upload on its way), is not taken."""
    out = []
    for f in sorted(_dir().iterdir()):
        ext = f.suffix.lower()
        if not f.is_file() or not is_id(f.stem) or ext not in ALLOWED_EXT:
            continue
        st = f.stat()
        if st.st_size == 0 or time.time() - st.st_mtime < 5:
            continue
        entry = {"id": f.stem, "name": f.name, "filename": f.name, "kind": _kind(ext), "size": st.st_size, "added": st.st_mtime}
        if entry["kind"] == "video":
            entry["sound"] = _has_sound(f)
        if entry["kind"] in ("image", "video"):
            entry["width"], entry["height"] = _dims(f, entry["kind"]) or (0, 0)
        out.append(entry)
    return out


def _read_index(p):
    """-> the list, or None when it is not a list. A file that cannot be read raises OSError (twice, so one locked moment does not count)."""
    for attempt in (0, 1):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, list) and all(isinstance(x, dict) for x in data) else None      # an entry that is not an entry makes the list damaged: it is set aside and made again
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None
        except OSError:
            if attempt:
                raise
            time.sleep(0.05)


def _load_index() -> list[dict]:
    p = _index_path()
    if p.exists():
        data = _read_index(p)
        if data is not None:
            return data
    with _LOCK:                                        # the same list is not made, copied and counted twice by two calls at once
        data = _read_index(p) if p.exists() else None
        if data is not None:
            return data
        from . import log
        kept = ""
        if p.exists():
            try:                                       # what is there is kept beside the new list, never overwritten (a second time under a new name)
                n = 0
                broken = p.with_name("index.json.broken")
                while broken.exists():
                    n += 1
                    broken = p.with_name(f"index.json.broken{n}")
                shutil.copyfile(p, broken)
                kept = f" A copy of the unreadable file was kept as {broken.name} in the media folder."
            except OSError:
                kept = " The unreadable file could not be copied, so it was left as it is until the next save."
        items = _rebuild_index()
        if not p.exists() and not items:
            return []
        log.alert("Media bin", f"The media list was {'unreadable' if p.exists() else 'missing'}, so it was made again from the files in the folder ({len(items)} found); "
                               f"names and notes given in the bin are the files' own now. Files from the media chain of a running render are not part of it.{kept}")
        try:
            _save_index(items)
        except OSError:
            pass
        return items


def _save_index(items: list[dict]) -> None:
    path = _index_path()
    tmp = path.with_name(f"{path.stem}.{uuid.uuid4().hex[:8]}.tmp")          # one per write: two writers never share a half-written file
    try:
        tmp.write_text(json.dumps(items, indent=2), encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    # a concurrent read never sees a half-written index


def _has_sound(path: Path) -> bool:
    """Whether a video carries an audio track. Anything unreadable counts as silent."""
    try:
        import av
        with av.open(str(path)) as container:
            return bool(container.streams.audio)
    except Exception:  # noqa: BLE001 -- av missing or an unreadable file: no sound is the safe answer
        return False


def _dims(path: Path, kind: str):
    """(width, height) of a picture or a video, or None when it cannot be read."""
    try:
        if kind == "image":
            from PIL import Image
            from shared.pictures import shown_size
            with Image.open(path) as im:
                return shown_size(im)
        if kind == "video":
            import av
            from shared.pictures import clip_size
            with av.open(str(path)) as container:
                s = container.streams.video[0]
                return clip_size(s, next(container.decode(s), None))
    except Exception:  # noqa: BLE001 -- an unreadable file simply has no known size
        pass
    return None


def listing() -> list[dict]:
    """Every upload, newest first. An entry whose file vanished is dropped
    rather than shown -- there is nothing behind it to open. A video says whether it has sound
    (`sound`), looked up once and kept: a reference with a soundtrack feeds the model two inputs."""
    items = _load_index()
    fresh = False
    for it in items:
        path = config.MEDIA_DIR / it.get("filename", "")
        if "export" not in it:             # kept before exports had a place of their own
            code = _EXPORT_NAME.match(str(it.get("name") or ""))
            it["export"] = bool(code) and code[1] != it.get("id")
            fresh = True
        if it.get("kind") == "video" and "sound" not in it and path.is_file():
            it["sound"] = _has_sound(path)
            fresh = True
        old = "upright" not in it          # its size was kept before turned photos and clips were understood
        if it.get("kind") in ("image", "video") and ("width" not in it or old) and path.is_file():      # looked up once and kept, like the sound
            dims = _dims(path, it["kind"])
            it["width"], it["height"] = dims if dims else (0, 0)
            it["upright"] = True
            fresh = True
    if fresh:
        with _LOCK:
            now = {it.get("filename"): it for it in _load_index()}          # what is stored now, so an upload that landed meanwhile is kept
            for it in items:
                cur = now.get(it.get("filename"))
                if cur is not None:
                    for k in ("sound", "width", "height", "upright", "export"):
                        if k in it:
                            cur[k] = it[k]
            if now:                                                        # nothing stored any more: nothing to fill in, and a deleted row must not come back
                _save_index(list(now.values()))
    forget_cleared_scratch()
    out = [it for it in items if not it.get("scratch") and not it.get("apart") and (config.MEDIA_DIR / it.get("filename", "")).is_file()]      # scratch files, and sounds that only live on a timeline, are not the user's: never listed
    out.sort(key=lambda i: i.get("added", 0), reverse=True)
    return out


def exports() -> set[str]:
    """The file names of the finished work kept in the bin (renders, sounds, clips saved from the timeline)."""
    return {it.get("filename", "") for it in _load_index() if it.get("export")}


def shown() -> set[str]:
    """The file names the bin lists: a file that only lies in its folder, or a sound that only lives on a timeline, is not one."""
    return {it.get("filename", "") for it in _load_index() if not it.get("scratch") and not it.get("apart")}


def get(mid: str) -> dict | None:
    if not is_id(mid):
        return None
    return next((it for it in _load_index() if it.get("id") == mid), None)


def save_upload(orig_name: str, data: bytes, limit=..., mid: str | None = None, apart: bool = False, export: bool = False) -> dict:
    """Write one uploaded file and record it; `export`: finished work, listed apart from what was brought in. Raises ValueError for anything
    this store refuses -- an empty upload, an extension not on the allowlist,
    or a file over MAX_BYTES -- so the route can turn that into a 400 naming
    why, rather than a file silently written and then never explained."""
    if not data:
        raise ValueError("that file is empty")
    limit = MAX_BYTES if limit is ... else limit       # an upload's limit (read now); a file the server made itself has none
    if limit is not None and len(data) > limit:
        raise ValueError(f"that file is over the {limit // (1024 * 1024)}MB limit")
    ext = Path(orig_name or "").suffix.lower()
    if ext not in ALLOWED_EXT:
        raise ValueError(f"{ext or 'that file type'} is not something FunUI imports")

    if mid is not None and not is_id(mid):
        raise ValueError("that is not a media id")
    mid = mid or uuid.uuid4().hex[:12]          # a given id is a copy of a file another FunUI holds (Remote Instance)
    filename = mid + ext
    _dir()
    tmp = config.MEDIA_DIR / f"{filename}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_bytes(data)
        tmp.replace(config.MEDIA_DIR / filename)
    finally:
        tmp.unlink(missing_ok=True)              # a full disk leaves nothing behind
    entry = {
        "id": mid,
        "name": (Path(orig_name or "").name or filename)[:MAX_NAME],
        "filename": filename,
        "kind": _kind(ext),
        "size": len(data),
        "added": time.time(),
        "export": bool(export),
    }
    if apart:
        entry["apart"] = True
    if entry["kind"] in ("video", "audio"):
        entry["sound"] = _has_sound(config.MEDIA_DIR / filename)
    if entry["kind"] in ("image", "video"):
        entry["width"], entry["height"] = _dims(config.MEDIA_DIR / filename, entry["kind"]) or (0, 0)
    # The write above needs no lock -- filename is this call's own uuid, so two
    # uploads never touch the same file. The index below is shared, and a
    # read here that raced another upload's write would silently drop it.
    with _LOCK:
        items = _load_index()
        items = [it for it in items if it.get("id") != entry["id"]]          # a list made again from the files may already hold this file
        items.append(entry)
        try:
            _save_index(items)
        except OSError:                          # the list could not take it: no file stays behind that nothing shows
            if not any(it.get("id") == mid for it in _load_index()):
                (config.MEDIA_DIR / filename).unlink(missing_ok=True)
            raise
    return entry


def extract_audio(source: dict) -> dict | None:
    """Keep a video's sound as a file of its own, independent of the video file's lifetime. It belongs to the timeline that
    plays it: the media bin does not list it until `to_bin`, and `forget_unused_sounds` removes it once no project names it."""
    import hashlib
    import subprocess
    import tempfile
    from . import video_pipe

    ref = source.get("media_id")
    if ref:
        path = path_for(ref)
    else:
        found = video_pipe.comfy_path(source.get("filename"), source.get("subfolder"), source.get("type"))
        path = Path(found) if found else None
    if path is None or path.suffix.lower() not in _VIDEO_EXT or not path.is_file():
        raise ValueError("The source video is missing or could not be opened.")
    stat = path.stat()
    stamp = f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    mid = hashlib.sha256(stamp.encode()).hexdigest()[:12]
    if existing := _sound_again(mid):
        return existing
    if not video_pipe.probe(str(path))[3]:
        return None
    with tempfile.TemporaryDirectory(prefix="funui-audio-") as temp:
        target = Path(temp) / "audio.m4a"
        result = subprocess.run([video_pipe.ffmpeg(), "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
                                 "-af", "aresample=first_pts=0", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(target)],
                                capture_output=True, timeout=300)
        if result.returncode or not target.is_file():
            raise ValueError("The sound could not be extracted from this video.")
        data = target.read_bytes()
    with _LOCK:
        if existing := _sound_again(mid):
            return existing
        return save_upload(f"{path.stem[:MAX_NAME - 10]} audio.m4a", data, limit=None, mid=mid, apart=True)


def seconds(mid: str) -> float | None:
    """How long a video or a sound of the bin is, for a browser that cannot read the file itself. None when nothing can tell."""
    path = path_for(mid)
    if path is None:
        return None
    try:
        import av
        with av.open(str(path)) as container:
            stream = next(iter(container.streams.video or container.streams.audio), None)
            if stream is not None and stream.duration and stream.time_base:
                return float(stream.duration * stream.time_base)
            return container.duration / av.time_base if container.duration else None
    except Exception:  # noqa: BLE001 -- an unreadable file simply has no known length
        return None


def _sound_again(mid: str) -> dict | None:
    """The sound already separated from this video, counted as fresh again."""
    kept = path_for(mid)
    if not kept:
        return None
    try:
        kept.touch()
    except OSError:
        pass
    return get(mid)


def to_bin(mid: str, name="") -> dict | None:
    """Show a separated sound among the bin's exports under `name`: from now on it is the user's own file."""
    with _LOCK:
        items = _load_index()
        for it in items:
            if it.get("id") == mid:
                if it.pop("apart", None):
                    it["added"], it["export"] = time.time(), True
                    it["name"] = " ".join(str(name or "").split())[:MAX_NAME] or it["name"]
                    _save_index(items)
                return it
    return None


#: A sound no project names is kept this long after it was last seen in one, so Undo in an open window still finds it.
SOUND_REST = 24 * 3600


def forget_unused_sounds() -> int:
    """Remove every separated sound that no saved project has named for a day (`unused`: since when). A project that cannot be read may still
    need its sounds, so nothing is removed then. -> how many were removed."""
    old = {}
    for it in _load_index():
        try:
            made = (config.MEDIA_DIR / it["filename"]).stat().st_mtime
            if it.get("apart") and time.time() - made > SOUND_REST:
                old[it["id"]] = made
        except (OSError, KeyError):
            continue
    if not old:
        return 0
    unused = list(old)
    try:
        for path in Path(config.PROJECTS_DIR).glob("*.json*"):         # damaged copies (.bad) count too
            text = path.read_text(encoding="utf-8", errors="replace")
            unused = [mid for mid in unused if mid not in text]
    except OSError:
        return 0
    now, over = time.time(), []
    with _LOCK:
        items, changed = _load_index(), False
        for it in items:
            if it.get("id") not in old:
                continue
            if it["id"] not in unused:
                changed = it.pop("unused", None) is not None or changed
            elif not isinstance(it.get("unused"), (int, float)) or it["unused"] < old[it["id"]]:          # separated again since
                it["unused"], changed = now, True
            elif now - it["unused"] > SOUND_REST:
                over.append(it["id"])
        if changed:
            _save_index(items)
    return sum(delete(mid) for mid in over)


def save_scratch(orig_name: str, data: bytes, folder) -> dict:
    """A picture, video or sound the app made for one run (a carried last frame, the end of the clip before): written into `folder`
    (the temporary files), answerable by id like any media but never listed in the bin. It goes when the folder is cleared;
    entries whose file is gone are dropped here."""
    if not data:
        raise ValueError("that file is empty")
    ext = Path(orig_name or "").suffix.lower()
    if ext not in _IMAGE_EXT | _VIDEO_EXT | _AUDIO_EXT:
        raise ValueError(f"{ext or 'that file type'} is not a picture, video or sound")
    mid = uuid.uuid4().hex[:12]
    target = Path(folder) / (WORKING + mid + ext)              # a working file: never among the results a person sees
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    # `filename` is the absolute path: MEDIA_DIR / <absolute> is that path, so path_for, delete and the thumbnails need no second case.
    entry = {"id": mid, "name": (Path(orig_name or "").name or target.name)[:MAX_NAME], "filename": str(target), "kind": _kind(ext),
             "size": len(data), "added": time.time(), "scratch": True}
    if entry["kind"] == "video":
        entry["sound"] = _has_sound(target)
    with _LOCK:
        items = [it for it in _load_index() if not (it.get("scratch") and not Path(it.get("filename", "")).is_file())]
        items = [it for it in items if it.get("id") != entry["id"]]          # a list made again from the files may already hold this file
        items.append(entry)
        _save_index(items)
    return entry


def forget_cleared_scratch() -> int:
    """Drop every working picture whose file is gone (the temporary files were emptied), with its
    thumbnail, so nothing about it is left to be answered later. -> how many were dropped."""
    with _LOCK:
        items = _load_index()
        gone = [it for it in items if it.get("scratch") and not Path(it.get("filename", "")).is_file()]
        if not gone:
            return 0
        _save_index([it for it in items if it not in gone])
    for it in gone:
        try:
            _thumb_file(it.get("id", "")).unlink(missing_ok=True)
        except OSError:
            pass
    return len(gone)


def path_for(mid: str) -> Path | None:
    it = get(mid)
    if not it:
        return None
    p = config.MEDIA_DIR / it["filename"]
    return p if p.is_file() else None


def content_type(mid: str) -> str:
    it = get(mid)
    if not it:
        return "application/octet-stream"
    return mimetypes.guess_type(it["filename"])[0] or "application/octet-stream"


def delete(mid: str) -> bool:
    with _LOCK:
        items = _load_index()
        keep, removed = [], None
        for it in items:
            if it.get("id") == mid:
                removed = it
            else:
                keep.append(it)
        if removed is None:
            return False
        _save_index(keep)
    for gone in (config.MEDIA_DIR / removed["filename"], _thumb_file(mid)):
        try:
            gone.unlink(missing_ok=True)
        except OSError:
            pass
    return True


def rename(mid: str, name) -> dict | None:
    """Change the display name only: the file on disk is addressed by id and never moves."""
    name = " ".join(str(name or "").split())[:MAX_NAME]
    if not name:
        raise ValueError("a name is needed")
    with _LOCK:
        items = _load_index()
        for it in items:
            if it.get("id") == mid:
                it["name"] = name
                _save_index(items)
                return it
    return None


MAX_SUBJECT = 600


def set_subject(mid: str, text) -> dict | None:
    """What this picture MEANS when it is a reference ("<Subject 1> is the woman in <Picture 1>..."). Empty clears it."""
    text = " ".join(str(text or "").split())[:MAX_SUBJECT]
    with _LOCK:
        items = _load_index()
        for it in items:
            if it.get("id") == mid:
                if text:
                    it["subject"] = text
                else:
                    it.pop("subject", None)
                _save_index(items)
                return it
    return None


MAX_TAG, MAX_TAGS = 40, 32


def set_tags(mid: str, tags) -> dict | None:
    """The person's own words for a file, in the order given. A word that differs only in its capitals counts once."""
    clean = {}
    for tag in tags if isinstance(tags, list) else []:
        tag = " ".join(str(tag).split())[:MAX_TAG].strip() if isinstance(tag, str) else ""
        if tag:
            clean.setdefault(tag.casefold(), tag)
    with _LOCK:
        items = _load_index()
        for it in items:
            if it.get("id") == mid:
                it["tags"] = list(clean.values())[:MAX_TAGS]
                _save_index(items)
                return it
    return None


#: Long edge of a grid thumbnail in px: headroom over the largest cell (240) for retina, and
#: far below the 4K original the grid used to download and decode in full just to draw a square.
THUMB_MAX_DIM = 320


def _thumb_file(mid: str) -> Path:
    return config.MEDIA_DIR / "thumbnails" / f"{mid}.jpg"


def thumb_path_for(mid: str) -> Path | None:
    """A small cached JPEG for an image or video, made on first request. None for audio, an
    unreadable source, or no ffmpeg for a video: the grid then draws its placeholder. Blocking."""
    it = get(mid)
    src = path_for(mid) if it and it.get("kind") in ("image", "video") else None
    if src is None:
        return None
    out = _thumb_file(mid)
    try:
        if out.is_file() and out.stat().st_mtime >= src.stat().st_mtime:
            return out
        out.parent.mkdir(parents=True, exist_ok=True)
        # Unique per attempt: two requests for a not-yet-cached id must not interleave in one temp file.
        tmp = out.with_name(f"{out.stem}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            if it["kind"] == "image":
                from PIL import Image
                from shared.pictures import upright
                with Image.open(src) as opened:
                    img = upright(opened)      # the browser shows it turned upright
                img.thumbnail((THUMB_MAX_DIM, THUMB_MAX_DIM))      # in place, keeps aspect, never upscales
                img.save(tmp, "JPEG", quality=82)
            else:
                import shutil
                import subprocess
                ff = shutil.which("ffmpeg")
                if not ff:
                    return None
                box = f"scale='min({THUMB_MAX_DIM},iw)':'min({THUMB_MAX_DIM},ih)':force_original_aspect_ratio=decrease"
                # -f mjpeg: the temp name's extension gives ffmpeg nothing to infer a container from
                subprocess.run([ff, "-y", "-i", str(src), "-vframes", "1", "-vf", box, "-f", "mjpeg", str(tmp)],
                               capture_output=True, check=True)
            tmp.replace(out)
        finally:
            tmp.unlink(missing_ok=True)
        return out if out.is_file() else None
    except Exception:                                  # noqa: BLE001 -- a thumbnail is never worth an error
        return None
