"""A project's videos file: a plain zip with the files its timeline plays and its scenes use, so the project can go on on another computer.

A project file holds settings only. What it names lives in two folders: generated videos in the temp folder, imported files in the media bin.
The zip keeps them apart the same way (`generated/`, `media/`) and lists the media bin's own words about its files in `files.json`. A saved copy also
has the project itself in it. Nothing is compressed: videos do not get smaller, and this way it takes seconds.

With Auto-save videos on, such a file stays beside the project (`projects/<id>.videos.zip`): new videos are added to it as they come onto the timeline.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import uuid
import zipfile
from pathlib import Path

from . import config, log, media, projects, video_pipe

LISTING, PROJECT = "files.json", "project.json"
_NAME = re.compile(r"\A[^\x00-\x1f/\\:*?\"<>|]{1,240}\Z")
_FOLDER = re.compile(r"\A[A-Za-z0-9_-]{1,60}\Z")
_NOTE = re.compile(r"\Afunui_raw_[^/\\]{1,240}\.json\Z")
SMALL = 64 << 20                    # bytes: more than any project or list of files takes
BLOCK = 1 << 20
_LOCK = threading.Lock()            # one writer of the files beside the projects
_WAITING: set = set()


# --- what belongs to a project --------------------------------------------------------------------

def _temp() -> Path | None:
    folder = video_pipe.comfy_dir("temp")
    return Path(folder) if folder else None


def _named(doc: dict):
    """({(subfolder, filename)} of the generated files on its timeline, {media ids it names anywhere})."""
    generated, ids = set(), set()

    def walk(value, timeline=False):
        if isinstance(value, dict):
            name = value.get("filename")
            if timeline and value.get("type") == "temp" and isinstance(name, str) and name:
                generated.add((str(value.get("subfolder") or "").replace("\\", "/").strip("/"), name))
            for key, item in value.items():
                walk(key)
                walk(item, timeline)
        elif isinstance(value, list):
            for item in value:
                walk(item, timeline)
        elif media.is_id(value):
            ids.add(value)

    for key, value in doc.items():
        if key != "id":
            walk(value, key in ("video_clips", "audio_tracks", "overlay_tracks"))
    return generated, ids


def _safe(sub: str, name: str) -> bool:
    return bool(_NAME.match(name)) and not name.startswith(".") and (not sub or bool(_FOLDER.match(sub))) \
        and (Path(name).suffix.lower() in media.ALLOWED_EXT or (not sub and bool(_NOTE.match(name))))


def files_of(doc: dict):
    """-> ({name in the zip: path here}, {media id: its entry in the bin}, how many files the project names that are not here)."""
    generated, ids = _named(doc)
    temp, out, entries, gone = _temp(), {}, {}, 0
    for sub, name in sorted(generated):
        if temp is None or not _safe(sub, name) or not (temp / sub / name).is_file():
            gone += 1
            continue
        out[f"generated/{sub + '/' if sub else ''}{name}"] = temp / sub / name
        first = video_pipe.raw_of({"filename": name, "subfolder": sub, "type": "temp"})          # what an upscaled video was made from: the next scene may continue from that
        if first["filename"] != name and first["type"] == "temp" and _safe(first["subfolder"], first["filename"]):
            out[f"generated/{first['subfolder'] + '/' if first['subfolder'] else ''}{first['filename']}"] = temp / first["subfolder"] / first["filename"]
            note = temp / video_pipe.raw_name(name)
            if note.is_file() and _safe("", note.name):
                out[f"generated/{note.name}"] = note
    known = {it.get("id"): it for it in media._load_index() if not it.get("scratch")} if ids else {}          # read once, not once per name
    for mid in sorted(ids & set(known)):
        entry, path = known[mid], config.MEDIA_DIR / str(known[mid].get("filename") or mid)
        if path.is_file():
            out[f"media/{path.name}"] = path
            entries[mid] = {k: entry[k] for k in ("name", "subject", "tags", "apart", "export") if entry.get(k)}
    played = {x.get(key) for t in ("video_clips", "audio_tracks", "overlay_tracks") for x in doc.get(t) or [] if isinstance(x, dict) for key in ("media_ref", "pinned_bin_ref")}
    gone += sum(1 for mid in played if media.is_id(mid) and mid not in entries)
    return out, entries, gone


def size_of(files: dict) -> int:
    total = 0
    for path in files.values():
        try:
            total += path.stat().st_size
        except OSError:
            pass
    return total


# --- writing --------------------------------------------------------------------------------------

def write(doc: dict, out) -> None:
    """The whole file, project included, into `out` (anything with write(); it is never asked to go back)."""
    files, entries, _gone = files_of(doc)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        z.writestr(PROJECT, json.dumps(doc, indent=2))
        z.writestr(LISTING, json.dumps({"v": 1, "media": entries}))
        for name, path in files.items():
            _add(z, name, path)


def _add(z, name: str, path: Path) -> None:
    info = zipfile.ZipInfo.from_file(path, name, strict_timestamps=False)
    with open(path, "rb") as src, z.open(info, "w", force_zip64=info.file_size > 1 << 30) as dst:
        shutil.copyfileobj(src, dst, BLOCK)


def beside(project_id: str) -> Path:
    if not projects.is_id(project_id):
        raise ValueError("that is not a project id")
    return config.PROJECTS_DIR / f"{project_id}.videos.zip"


def _wanted(doc: dict) -> bool:
    return (doc.get("editor_settings") or {}).get("autosave_videos") is True


def update(project_id: str) -> bool:
    """Bring the videos file beside the project up to date. -> whether it was written. New files are added at its end; it is made anew when it cannot be
    read, or when most of what it holds is no longer used."""
    with _LOCK:
        project = projects.get(project_id)
        if project is None or not _wanted(project.to_dict()):
            return False
        path = beside(project_id)
        files, entries, _gone = files_of(project.to_dict())
        try:
            with zipfile.ZipFile(path) as z:
                held = {i.filename: i.file_size for i in z.infolist()}
                was = z.read(LISTING).decode("utf-8", "replace") if LISTING in held else ""
                still = {n for n in _wants(project.to_dict(), z) if n in held}
        except (OSError, zipfile.BadZipFile, ValueError):
            held, was, still = None, "", set()
        try:                                          # a file that is gone from the bin keeps its name in here
            old = {k: v for k, v in json.loads(was)["media"].items() if any(n[6:18] == k for n in still if n.startswith("media/"))}
        except (ValueError, KeyError, AttributeError, TypeError):
            old = {}
        listing = json.dumps({"v": 1, "media": {**old, **entries}}, sort_keys=True)
        if held is None:
            if not files:
                return False
            _anew(path, files, listing, None, set())
            return True
        new = {n: p for n, p in files.items() if n not in held}
        used = sum(held[n] for n in still | (set(files) & set(held)))
        if sum(held.values()) - used > max(used, 1 << 20):
            _anew(path, files, listing, path, still - set(files))
            return True
        if not new and was == listing:
            return False
        before = path.stat().st_size
        try:
            with zipfile.ZipFile(path, "a", zipfile.ZIP_STORED, allowZip64=True) as z:
                z.start_dir = before                  # after the old list of contents, not over it: it stays good until the new one is written
                for name, src in new.items():
                    _add(z, name, src)
                if was != listing:
                    z.filelist[:] = [i for i in z.filelist if i.filename != LISTING]
                    z.NameToInfo.pop(LISTING, None)
                    z.writestr(LISTING, listing)
        except BaseException:
            os.truncate(path, before)
            raise
        return True


def _anew(path: Path, files: dict, listing: str, old, also: set) -> None:
    """`also`: what only the old file still has."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
            z.writestr(LISTING, listing)
            for name, src in files.items():
                _add(z, name, src)
            if also:
                with zipfile.ZipFile(old) as was:
                    for name in sorted(also):
                        with was.open(name) as src, z.open(zipfile.ZipInfo(name), "w", force_zip64=True) as dst:
                            shutil.copyfileobj(src, dst, BLOCK)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _wants(doc: dict, z) -> set:
    """The names in this zip that the project needs, whether or not they are on this computer."""
    generated, ids = _named(doc)
    out = {f"generated/{sub + '/' if sub else ''}{name}" for sub, name in generated}
    held = set(z.namelist())
    for _sub, name in list(generated):
        note = f"generated/{video_pipe.raw_name(name)}"
        if note in held:
            out.add(note)
            try:
                first = json.loads(z.read(note)) if z.getinfo(note).file_size < 1 << 16 else {}
                out.add("/".join(x for x in ("generated", str(first.get("subfolder") or ""), str(first.get("filename") or "")) if x))
            except (ValueError, AttributeError, zipfile.BadZipFile):
                pass
    return out | {n for n in held if n.startswith("media/") and n[6:18] in ids}


def touch(project: projects.Project) -> None:
    """The project was saved: its videos file follows on a thread of its own, once for all the saves meanwhile."""
    if not _wanted(project.to_dict()):
        return
    pid = project.id
    if pid in _WAITING:
        return
    _WAITING.add(pid)

    def work():
        _WAITING.discard(pid)                        # a save from here on may change what is needed: it asks again
        try:
            update(pid)
        except Exception as exc:  # noqa: BLE001 -- the project itself is saved; this is its copy of the videos
            log.once(f"videos-file:{pid}:{exc}", log.WARNING, "projects", f"The videos file of “{project.name or pid}” could not be written: {exc}")
    threading.Thread(target=work, daemon=True, name="funui-videos-file").start()


def forget(project_id: str) -> None:
    with _LOCK:
        beside(project_id).unlink(missing_ok=True)


# --- reading --------------------------------------------------------------------------------------

def _put(z, info, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{uuid.uuid4().hex[:8]}.tmp")
    try:
        with z.open(info) as src, open(tmp, "wb") as out:
            shutil.copyfileobj(src, out, BLOCK)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def _place(z, infos) -> int:
    """Put these entries of the zip where the app looks for them. What is here already stays as it is. -> how many files came."""
    temp, count = _temp(), 0
    try:
        listing = json.loads(z.read(LISTING)) if LISTING in z.namelist() and z.getinfo(LISTING).file_size < SMALL else {}
        told = listing.get("media") if isinstance(listing.get("media"), dict) else {}
    except (ValueError, AttributeError):
        told = {}
    todo = []
    for info in infos:
        kind, _, rest = info.filename.partition("/")
        sub, _, name = rest.rpartition("/")
        if kind == "generated" and temp is not None and _safe(sub, name):
            if _NOTE.match(name) and info.file_size > 1 << 16:
                continue
            if not (temp / sub / name).exists():
                todo.append((info, temp / sub / name, None))
        elif kind == "media" and not sub and media.is_id(Path(name).stem) and Path(name).suffix in media.ALLOWED_EXT and media.get(Path(name).stem) is None:
            todo.append((info, None, Path(name).stem))
    need = sum(i.file_size for i, _d, _m in todo)
    room = shutil.disk_usage(temp if temp is not None and temp.exists() else config.ROOT).free
    if need > room:
        raise ValueError(f"These files need {need / 1e9:.1f} GB, and this computer has {room / 1e9:.1f} GB free.")
    for info, dest, mid in todo:
        if dest is not None:
            _put(z, info, dest)
        else:
            own = told.get(mid) if isinstance(told.get(mid), dict) else {}
            ext = Path(info.filename).suffix
            media.save_upload(Path(str(own.get("name") or mid)).stem[:media.MAX_NAME - 10] + ext, z.read(info), limit=None, mid=mid, apart=own.get("apart") is True, export=own.get("export") is True)
            if own.get("subject"):
                media.set_subject(mid, own["subject"])
            if own.get("tags"):
                media.set_tags(mid, own["tags"])
        count += not (dest is not None and _NOTE.match(dest.name))
    return count


def take_in(path, alone: bool = True) -> dict:
    """A videos file from elsewhere: its files go where the app looks for them. -> {"files": how many came, "project": the project in it, or None}.
    `alone`: no project file came with it, so it must hold the project itself. Raises ValueError when it is not such a file."""
    try:
        with zipfile.ZipFile(path) as z:
            held = {i.filename: i for i in z.infolist()}
            if LISTING not in held:
                raise ValueError("That is not a videos file of FunUI.")
            doc = None
            if PROJECT in held and held[PROJECT].file_size < SMALL:
                try:
                    doc = json.loads(z.read(PROJECT))
                except ValueError:
                    doc = None
            if alone and not (isinstance(doc, dict) and "scenes" in doc):
                raise ValueError("This videos file holds no project. Choose its project file (.json) together with it.")
            return {"files": _place(z, held.values()), "project": doc if isinstance(doc, dict) else None}
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError, EOFError) as exc:
        raise ValueError(f"The videos file is damaged or not complete: {exc}") from None


def restore(project: projects.Project) -> int:
    """Files of this project that are gone from this computer come back from the videos file beside it, when there is one."""
    path = beside(project.id)
    if not path.is_file():
        return 0
    try:
        with _LOCK, zipfile.ZipFile(path) as z:
            wants = _wants(project.to_dict(), z)
            return _place(z, [i for i in {i.filename: i for i in z.infolist()}.values() if i.filename in wants])
    except (OSError, ValueError, zipfile.BadZipFile, NotImplementedError, RuntimeError, EOFError) as exc:
        log.once(f"videos-file-read:{project.id}:{exc}", log.WARNING, "projects", f"The videos file of “{project.name or project.id}” could not be read: {exc}")
        return 0
