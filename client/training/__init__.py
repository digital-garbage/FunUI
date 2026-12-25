"""LoRA training sets on this computer: the saved sets, their captions, rated results as training data, the automatic taggers.

The media lives here (the Media bin, the results copied from the backend), so everything about *choosing and describing* the data is
answered by the client. Only the learning itself runs on the backend (see `client/training/run.py`).
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from aiohttp import web

from core import media
from . import captions, frames, media_io, rated, store, taggers

USES = {"normal": "liked and your own media", "avoid": "disliked results, to train an 'avoid' LoRA", "all": "everything in the set"}
ALGORITHMS = ("LoRA", "LoHa", "LoKr", "OFT")
POSITIVE = ("own", "liked")
NEGATIVE = ("disliked", "bad_composition", "bad_image")

#: set by `register`: the file a result of this computer has, by name (Runs.file)
_result_file = lambda name: None          # noqa: E731


def pick(doc: dict, use: str) -> list[dict]:
    """The items a run trains on. 'normal' leaves out what was disliked, 'avoid' keeps only that, 'all' keeps everything."""
    keep = {"normal": POSITIVE, "avoid": NEGATIVE, "all": POSITIVE + NEGATIVE}.get(use)
    if keep is None:
        raise ValueError(f"use is one of {sorted(USES)}, not {use!r}")
    return [i for i in doc["items"] if i["label"] in keep]


def bin_path(media_id: str):
    try:
        return media.path_for(media_id)
    except Exception:                                    # noqa: BLE001 -- a bin entry that is gone is a missing file, said by the caller
        return None


def find(src: dict):
    """The file an item points at on this computer, or None when it is gone."""
    if src.get("kind") == "bin":
        return store.resolve(src, {}, bin_path)
    kept = None if src.get("subfolder") else _result_file(str(src.get("filename") or ""))
    if kept is not None:
        return Path(kept)
    own = store.kept(src)
    if own is not None:
        return own
    from core.video_pipe import comfy_path
    path = comfy_path(src.get("filename"), src.get("subfolder") or "", src.get("type") or "output")
    return Path(path) if path and Path(path).is_file() else None


def plan_items(set_name: str, use: str):
    """(items with their files, problems)."""
    doc = store.get(set_name)
    if doc is None:
        return [], [f"there is no training set called {set_name!r}"]
    problems, found = [], []
    chosen = pick(doc, use)
    if not chosen:
        problems.append(f"the set {set_name!r} has nothing to train on for 'use: {use}' ({USES[use]})")
    for item in chosen:
        path = find(item["src"])
        if path is None:
            problems.append(f"{item['name'] or item['id']} is no longer there")
            continue
        found.append((item, path))
    return found, problems


def _bad(why, status=400):
    return web.json_response({"why": why}, status=status)


def register(table, base: str, result_file=None, on_backend=lambda: None) -> None:
    """`on_backend()`: whether the connected backend has the add-on; None when that is not known."""
    global _result_file
    if result_file is not None:
        _result_file = result_file
    base = base + "/api/m/training_lora"
    store.forget_unused()
    from core import projects, shortcuts

    def expand(t):
        return shortcuts.expand(t, seed=1)

    async def off(fn, *args):
        return await asyncio.to_thread(fn, *args)

    @table.get(base + "/state")
    async def _state(_req):
        from core import addons
        there = await off(on_backend)                          # the training runs there, so that is where the add-on has to be
        return web.json_response({"enabled": addons.enabled("lora_training") if there is None else there, "uses": USES, "algorithms": list(ALGORITHMS),
                                  "labels": list(store.LABELS), "rated_labels": rated.LABEL_TITLES})

    @table.get(base + "/sets")
    async def _sets(_req):
        return web.json_response({"sets": store.summaries()})

    @table.post(base + "/sets")
    async def _create(req):
        try:
            body = await req.json()
            name = str(body.get("name") or "")
            if not store.valid_name(name):
                return _bad("A set's name is Latin letters (a to z), digits, spaces, dots, - and _, up to 60, and begins with a letter or digit.")
            return web.json_response(store.create(name))
        except (ValueError, TypeError, AttributeError) as exc:
            return _bad(str(exc))

    @table.get(base + "/sets/{name}")
    async def _get(req):
        doc = store.get(req.match_info["name"]) if store.valid_name(req.match_info["name"]) else None
        return web.json_response(doc) if doc else _bad("There is no such set.", 404)

    @table.put(base + "/sets/{name}")
    async def _put(req):
        name = req.match_info["name"]
        if not store.valid_name(name):
            return _bad("That is not a set name.")
        try:
            doc = store.save(name, await req.json())
            await off(store.keep, doc["items"], find)
            return web.json_response(doc)
        except (ValueError, TypeError) as exc:
            return _bad(str(exc))

    @table.delete(base + "/sets/{name}")
    async def _delete(req):
        name = req.match_info["name"]
        return web.json_response({"deleted": store.valid_name(name) and store.delete(name)})

    @table.post(base + "/sets/{name}/add")
    async def _add(req):
        name = req.match_info["name"]
        if not store.valid_name(name):
            return _bad("That is not a set name.")
        try:
            body = await req.json()
            entries = body.get("entries")
            doc, added = store.add(name, entries)
            await off(store.keep, doc["items"], find)
        except (ValueError, TypeError, AttributeError) as exc:
            return _bad(str(exc))
        return web.json_response({"set": doc, "added": added})

    @table.post(base + "/sets/{name}/bulk")
    async def _bulk(req):
        name = req.match_info["name"]
        doc = store.get(name) if store.valid_name(name) else None
        if doc is None:
            return _bad("There is no such set.", 404)
        try:
            body = await req.json()
            ids = body.get("ids")
            changed = captions.bulk(doc["items"], body.get("op"), body.get("tag"), body.get("new"), set(ids) if isinstance(ids, list) else None)
            return web.json_response({"set": store.save(name, doc), "changed": changed})
        except (ValueError, TypeError, AttributeError) as exc:
            return _bad(str(exc))

    def rated_results(include, want):
        docs = []
        for entry in projects.listing():
            project = projects.get(entry["id"])
            if project is not None:
                docs.append({**project.to_dict(), "id": entry["id"]})
        doc_of = {d["id"]: d for d in docs}
        parts = [p for p in (include or "main").split(",") if p in rated.INCLUDE]
        found = rated.scan(docs, expand, shortcuts.resolve_variables, parts)
        here = [(r, find({"kind": "output", **r["media"]})) for r in found]
        paths = {id(r): p for r, p in here if p}                                 # a rating is not a video: only results still on this computer
        out = []
        for r in rated.once([r for r, p in here if p]):
            path = paths[id(r)]
            doubtful = not rated.is_this_video(r, path)
            r = {**r, "caption": rated.prompt_caption(r["prompt_text"], doc_of.get(r["project"]), parts, expand, shortcuts.resolve_variables)}
            out.append({**r, "doubtful": doubtful})
        if want:
            out = [r for r in out if r["label"] == want]
        counts = {label: sum(1 for r in out if r["label"] == label) for label in rated.LABEL_TITLES}
        return {"results": out, "counts": counts, "doubtful": sum(1 for r in out if r["doubtful"])}

    @table.get(base + "/rated")
    async def _rated(req):
        return web.json_response(await off(rated_results, req.rel_url.query.get("include"), req.rel_url.query.get("label")))

    @table.post(base + "/clips")
    async def _clips(req):
        """Frame count and rate of video sources, by source key: what the pickers show beside a clip."""
        body = await req.json()

        def work():
            out = {}
            for raw in (body.get("srcs") or [])[:500] if isinstance(body, dict) else []:
                src = store.clean_src(raw)
                path = find(src) if src else None
                info = media_io.clip_info(path) if path and store.kind_of(path.name) == "video" else None
                if info:
                    out[store.src_key(src)] = info
            return out
        return web.json_response({"clips": await off(work)})

    @table.get(base + "/taggers")
    async def _taggers(_req):
        return web.json_response({"taggers": taggers.listing(), "job": {k: v for k, v in taggers.job.items() if k != "results"}})

    @table.post(base + "/taggers/download")
    async def _download(req):
        body = await req.json()
        return web.json_response({"started": taggers.download(str(body.get("tagger") or ""))})

    @table.post(base + "/taggers/remove")
    async def _remove(req):
        body = await req.json()
        return web.json_response({"removed": taggers.remove(str(body.get("tagger") or ""))})

    @table.post(base + "/autotag")
    async def _autotag(req):
        body = await req.json()
        name = str(body.get("set") or "")
        doc = store.get(name) if store.valid_name(name) else None
        if doc is None:
            return _bad("There is no such set.", 404)
        tagger = str(body.get("tagger") or "")
        if not taggers.ready(tagger):
            return _bad("Download that tagger first.")
        ids = body.get("ids")
        targets = []
        for item in [i for i in doc["items"] if not isinstance(ids, list) or i["id"] in ids]:
            path = find(item["src"])
            if path is not None:
                targets.append((item["id"], path, item.get("name")))
        options = {k: body[k] for k in ("general", "character", "characters", "blocked", "limit") if k in body}
        if isinstance(options.get("limit"), float) and options["limit"] == options["limit"]:
            options["limit"] = int(options["limit"])
        started = taggers.autotag(tagger, targets, options, lambda p: frames.picture(p), name, "replace" if body.get("mode") == "replace" else "add")
        return web.json_response({"started": started, "total": len(targets)})

    @table.get(base + "/autotag")
    async def _autotag_state(_req):
        return web.json_response(dict(taggers.job))

    @table.post(base + "/autotag/taken")
    async def _autotag_taken(_req):
        """The editor has put the results into the set: a page opened later does not do it again."""
        taggers.job["taken"] = True
        return web.json_response({"ok": True})

    @table.post(base + "/autotag/cancel")
    async def _autotag_cancel(_req):
        taggers.cancel()
        return web.json_response({"ok": True})
