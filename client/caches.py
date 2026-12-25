"""What FunUI keeps on this computer and can do without: one row and one Delete per kind, for Composer > Files.

Projects, the media bin, the results folder, training sets, connections and settings are not here: they are the person's
own, not copies. What features learned from ratings is listed under its Taste key.
"""

import asyncio
import shutil
from pathlib import Path

from aiohttp import web

from core import config, jobs, log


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


def empty(folder) -> None:
    """Everything in `folder` goes, the folder itself stays."""
    folder = Path(folder)
    for old in list(folder.iterdir()) if folder.is_dir() else ():
        try:
            shutil.rmtree(old) if old.is_dir() and not old.is_symlink() else old.unlink()
        except OSError:
            pass


def table(state: Path, temp: Path, runs) -> dict:
    """{id: (title, hint, what is lost, () -> files, () -> None that deletes them)}"""
    from . import taste, videoprep
    from .training import taggers
    from engine.modules.block_map import client as block_map
    from engine.modules.phrase_probe import client as phrase_probe

    def drop_temp():
        if runs.working() or jobs.busy():
            raise Busy("Something is being made right now. Wait until it is finished, or stop it, and delete then.")
        empty(temp)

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
        "generated": ("Generated files", "Clips, pictures, upscales and previews made since FunUI started. FunUI empties this by itself at every start.",
                      "Delete everything generated since FunUI started? Clips on the timeline that show these files lose them. What is in the media bin or was exported stays.",
                      lambda: _under(temp), drop_temp),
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
