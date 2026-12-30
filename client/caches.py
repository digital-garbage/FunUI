"""What FunUI keeps on this computer and can do without: one row and one Delete per kind, for Composer > Files.

Projects, the media bin, the results folder, training sets, connections and settings are not here: they are the person's
own, not copies. What features learned from ratings is listed under its Taste key.
"""

import asyncio
from pathlib import Path

from aiohttp import web

from core import config, jobs, log, projects, video_pipe


class Busy(Exception):
    """Something is using these files now; the text says what."""


def _under(folder) -> list:
    """Every file below `folder`. A link is a file of this folder, whatever it points at."""
    folder, out = Path(folder), []
    try:
        for path in folder.iterdir():
            if path.is_dir() and not path.is_symlink():
                out += _under(path)
            else:
                out.append(path)
    except OSError:
        pass                                            # not made yet, or gone meanwhile
    return out


def _remove(paths) -> None:
    for path in paths:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            raise Busy(f"{path.name} could not be deleted: {exc.strerror or exc}") from exc


def spare(temp) -> list:
    """The files of the temp folder that no saved project has on its timeline. What a video on a timeline was made from (before an upscale or an
    interpolation) stays with it, for a next scene may continue from that. Raises OSError when a project cannot be read."""
    temp, used = Path(temp), projects.timeline_files()
    for _sub, name in list(used):
        first = video_pipe.raw_of({"filename": name, "type": "temp"})
        used |= {(first["subfolder"], first["filename"]), ("", video_pipe.raw_name(name)), ("", video_pipe.parts_name(name))}
    names = {name for sub, name in used if sub is None}
    where = lambda path: "" if path.parent == temp else path.parent.relative_to(temp).as_posix()                    # noqa: E731
    return [path for path in _under(temp) if path.name not in names and (where(path), path.name) not in used]


def clear(temp) -> None:
    """Everything generated that is on no timeline goes, and the folders left empty by it."""
    for path in spare(temp):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass                                        # in use: the next start tries again
    for folder in sorted((p for p in Path(temp).rglob("*") if p.is_dir() and not p.is_symlink()), key=lambda p: len(p.parts), reverse=True):
        try:
            folder.rmdir()
        except OSError:
            pass                                        # something stayed in it


def table(state: Path, temp: Path, runs) -> dict:
    """{id: (title, hint, what is lost, () -> files, () -> None that deletes them)}"""
    from . import taste, videoprep
    from .training import taggers
    from engine.modules.block_map import client as block_map
    from engine.modules.phrase_probe import client as phrase_probe

    def drop_temp():
        if runs.working() or jobs.busy():
            raise Busy("Something is being made right now. Wait until it is finished, or stop it, and delete then.")
        try:
            clear(temp)
        except OSError as exc:
            raise Busy(f"A project could not be read ({exc.strerror or exc}), so nothing was deleted: it may need these files.") from exc

    def generated():
        try:
            return spare(temp)
        except OSError:
            return []                                   # a project that cannot be read may need any of them

    def drop_taggers():
        if taggers.job.get("state") == "running":
            raise Busy("A tagger is working right now. Delete when it is finished.")
        for row in taggers.listing():
            if row["state"] == "downloading":
                raise Busy("A tagger is being downloaded right now. Delete when it is finished.")
        for row in taggers.listing():
            taggers.remove(row["id"])

    prompts, thumbs, prints = taste.prompts_dir, lambda: config.MEDIA_DIR / "thumbnails", Path(state) / "media-hashes.json"
    only = lambda path: [path] if path.is_file() else []                      # noqa: E731
    return {
        "generated": ("Generated files", "Clips, pictures, upscales and previews that are on no project's timeline. FunUI deletes them by itself at every start.",
                      "Delete every generated file that is on no project's timeline? That includes the other takes of your scenes. Videos on a timeline, the media bin and exports stay.",
                      generated, drop_temp),
        "prepared": ("Prepared reference videos", "Reference videos already cut and resized for a run. Made again when a run needs them.",
                     "Delete the prepared copies of your reference videos? The videos themselves stay.",
                     lambda: _under(videoprep.folder()), videoprep.forget),
        "thumbnails": ("Media bin thumbnails", "The small pictures of the media bin. Made again when the media bin shows the files.",
                       "Delete the small pictures of the media bin? The files themselves stay.",
                       lambda: _under(thumbs()), lambda: _remove(_under(thumbs()))),
        "fingerprints": ("Media bin fingerprints", "Tell FunUI which files the backend has already. Made again by themselves.",
                         "Delete the fingerprints of the media bin? The files themselves stay; FunUI reads them once more to know them again.",
                         lambda: only(prints), lambda: _remove(only(prints))),
        "prompts": ("Encoded prompts", "Your past prompts in encoded form, as numbers. With them, features that learn know a prompt again. Deleting anything under a Taste key deletes these too.",
                    "Delete the encoded form of your past prompts? Your ratings stay. A prompt is encoded again at its next run.",
                    lambda: _under(prompts()), taste.forget_prompts),
        "block_map": ("Block map", "The measured maps, one per model size.", "Delete all measured block maps? Measure again to get them back.",
                      lambda: sorted(block_map.folder().glob("*_blocks.json")), block_map.clear),
        "phrase_probe": ("Phrase probe", "The latest result.", "Delete the latest result of Phrase probe?",
                         lambda: only(phrase_probe.latest_file()), phrase_probe.clear),
        "taggers": ("Tagger models", "Downloaded for tagging training pictures.", "Delete all downloaded tagger models? They are downloaded again when you ask for them. Your training sets and tags stay.",
                    lambda: _under(config.TRAINING_DIR / "taggers"), drop_taggers),
        "log": ("Log", "The app's last messages, kept so that a crash does not take them.", "Delete the app's log? The log of the backend stays.",
                lambda: only(Path(config.LOG_FILE)), log.forget),
    }


def register(routes, base: str, state: Path, temp: Path, runs) -> None:
    def rows() -> list:
        out = []
        for name, (title, hint, lost, files, _drop) in table(state, temp, runs).items():
            count = size = 0
            for path in files():
                try:
                    size += path.lstat().st_size
                    count += 1
                except OSError:
                    pass                                # gone meanwhile
            if size:
                out.append({"id": name, "title": title, "hint": hint, "lost": lost, "files": count, "size": size})
        return out

    @routes.get(base + "/api/caches")
    async def _caches(_req):
        return web.json_response({"caches": await asyncio.to_thread(rows)})

    @routes.delete(base + "/api/caches/{name}")
    async def _cache_delete(req):
        row = table(state, temp, runs).get(req.match_info["name"])
        if row is None:
            return web.json_response({"why": "FunUI has no such cache."}, status=404)
        try:
            await asyncio.to_thread(row[4])
        except Busy as exc:
            return web.json_response({"why": str(exc)}, status=409)
        return web.json_response({"caches": await asyncio.to_thread(rows)})
