"""The app server's routes for projects, media, shortcuts, story markers, temp files and the install status.

`register()` takes the route table, so the real routes can be mounted on a throwaway app in a test. The handlers are
thin adapters over pure functions in `serve`.
"""

import asyncio
import json

from . import (config, control as control_mod, graph as graph_mod, log, media, probe as probe_mod,
               projects,
               prompt_build,
               settings_card,
               shortcuts as shortcuts_mod,
               suggestions,
               story,
               sysinfo,
               temp_files,
                              update as update_mod,
               registry as registry_mod, serve as static)
from .contract import CONTRACT_VERSION
from .relations import order
from .traits import split

# aiohttp is guarded so the pure helpers here import without it.
try:
    from aiohttp import web
except Exception:
    web = None

def _respond(served):
    if served.status != 200:
        return web.Response(status=served.status, headers=served.headers)
    reply = web.Response(
        body=served.body,
        content_type=served.content_type,
        headers=served.headers,
    )
    if served.content_type.startswith("text/") or served.content_type.endswith(("javascript", "json", "svg+xml")):
        reply.enable_compression()                      # about a megabyte of script becomes a fraction of that over a rental's link
    return reply


def _serve_under(req, root, allowed):
    # match_info keeps dot-segments intact for a request as it arrives on the
    # wire (aiohttp does not collapse them during matching), so a traversal
    # reaches resolve() and is refused there. Note that aiohttp's own TestClient
    # normalises the URL before sending -- a test written with it cannot see
    # this path at all, which is why test_routes.py uses a raw socket.
    return _respond(static.serve(root, req.match_info["tail"], allowed,
                                 req.headers.get("If-None-Match"), req.query.get("v")))


def modules(rescan=False):
    """The one shared scan. Held in `registry` so the nodes and the app cannot
    end up describing different sets of modules in the same session."""
    return registry_mod.current(rescan)


def _provider_failed(what, exc, spec=None):
    """A provider raised while answering: said once per provider and kind of error, then skipped."""
    who = f"{what} ({spec.id})" if spec is not None else what
    log.once(f"provider:{who}:{type(exc).__name__}", log.WARNING, who, f"failed while answering -- {type(exc).__name__}: {exc}")


def optional_nodes():
    """{node class: {"pass": ...}} from every module that says which of its pipeline's nodes it can run without."""
    table = {}
    for spec, make in modules().providers("optional_nodes"):
        try:
            table.update(make() or {})
        except Exception as exc:  # noqa: BLE001
            _provider_failed("optional_nodes", exc, spec)
    return table


def settings_sinks():
    """Every place a module says the app's settings can be put: [{node, input}]."""
    found = []
    for _spec, make in modules().providers("settings_sink"):
        try:
            sink = make()
        except Exception as exc:  # noqa: BLE001
            _provider_failed("settings_sink", exc, _spec)
            continue
        if isinstance(sink, dict) and sink.get("node") and sink.get("input"):
            found.append({"node": sink["node"], "input": sink["input"]})
    return found


def refresh_options():
    """Let a module re-read the choices of a setting whose list lives outside the code (a folder of files).
    `setting_options()` answers {setting: [{"value", "label"}]}; the default follows when it fell out of the list."""
    for spec, make in modules().providers("setting_options"):
        try:
            for key, options in (make() or {}).items():
                declared = spec.settings.get(key)
                if declared is None or declared.get("type") != "enum" or not options:
                    continue
                declared["options"] = list(options)
                if declared.get("default") not in [o["value"] for o in options]:
                    declared["default"] = options[0]["value"]
        except Exception as exc:  # noqa: BLE001
            _provider_failed("setting_options", exc, spec)


def manifest(traits=None):
    """What the browser is told: only modules that loaded and validated.

    A module that failed is absent from `modules` entirely -- the UI renders
    what announced itself, so absence here is what makes it absent on screen.
    `failed` is carried alongside for the modules dump, never for rendering.
    """
    refresh_options()
    reg = modules()
    specs = list(reg.specs.values())

    incompatible = []
    if traits is not None:
        specs, incompatible = split(specs, traits)

    ordered, rejected = order(specs)
    # `serves`: what a module provides that some installed module uses. Its settings matter only while one
    # of those users is on, so the app hides them otherwise (the taste key with no learning feature).
    used = {cap for spec in reg.specs.values() for cap in spec.uses}

    return {
        "contract": CONTRACT_VERSION,
        "installed": sorted(reg.specs),         # every module that loaded, whatever the model: a saved setting for any other id belongs to nothing
        "modules": [dict(spec.to_manifest(), serves=sorted(used & set(spec.provides))) for spec in ordered],
        "failed": (
            [{"where": where, "why": why} for where, why in reg.failed]
            + [{"where": spec.source, "why": why} for spec, why in rejected]
        ),
        "incompatible": [
            {"id": spec.id, "requires": spec.requires} for spec in incompatible
        ],
        # Which modules the person can switch, and which are quarantined after a fault.
        "control": control_mod.state(ordered),
        # Where the settings live in a pipeline: the app reads and writes them there, and nowhere else.
        "sinks": settings_sinks(),
    }


def register(routes, prefix=None):
    """Attach FunUI's routes to an aiohttp route table."""
    P = config.UI_PREFIX if prefix is None else prefix

    # Serializes every git-mutating route (including the remote fetch inside
    # status). Created fresh here, not at module import: an `asyncio.Lock`
    # binds to whichever event loop first acquires it, and register() runs
    # once per real server process but once per TEST too, each on its own
    # loop -- a module-level lock reused across those raised "bound to a
    # different event loop" the moment a second test tried it.
    #
    # Without it, two requests -- two tabs, or a double-click before the
    # client's own disable takes effect -- could run two real
    # `git` subprocesses against the same working tree at once: index.lock
    # contention at best, a checkout's branch switch interleaved with a
    # pull's fetch/merge at worst.
    _git_lock = asyncio.Lock()

    from . import envelope_http
    envelope_http.register(routes, P)



    @routes.post(P + "/api/control/release")
    async def _control_release(req):
        """Turn a quarantined module back on: {"id": "<module id>"}."""
        try:
            body = await req.json()
        except ValueError:
            body = None
        mid = body.get("id") if isinstance(body, dict) else None
        if not isinstance(mid, str) or mid not in modules().specs:
            return web.json_response({"detail": "Name a module that is installed."}, status=400)
        return web.json_response({"released": control_mod.release(mid)})



    def _pipeline():
        """Whatever module offers a default pipeline, or nothing.

        Core does not hold one: a default pipeline is feature content, and the
        point of it being data is that it can be replaced by other data.
        """
        for _spec, make in modules().providers("default_pipeline"):
            return make()
        return []


    # A module's own routes live under its id, so two modules can never collide
    # and turning one off takes its routes with it on the next start.
    for spec, mount in modules().providers("routes"):
        try:
            mount(routes, f"{P}/api/m/{spec.id}", web)
        except Exception as exc:  # noqa: BLE001
            _provider_failed(f"{spec.id}.routes", exc)

    @routes.post(P + "/api/settings-card")
    async def _settings_card(req):
        """Render the CALLER's pipeline as a PNG. See core/settings_card.py.

        The pipeline is stateless server-side (same reason /api/pipeline is a
        GET that always rebuilds the default graph): the client holds the one
        live copy of what is actually loaded, including any unsaved edit, so
        it is the client that sends `slots` here rather than this route
        re-deriving them. Host facts (torch/CUDA/GPU) are the one thing the
        SERVER knows and the browser does not, which is why those still come
        from sysinfo.collect() rather than the request body.
        """
        try:
            body = await req.json()
        except Exception:  # noqa: BLE001
            return web.json_response({"problems": ["that is not JSON"]}, status=400)
        if not isinstance(body, dict):
            return web.json_response(
                {"problems": [f"a request is an object, not a {type(body).__name__}"]},
                status=400)
        slots = body.get("slots")
        if slots is None:
            slots = _pipeline()
        malformed = graph_mod.shape_problems(slots)
        if malformed:
            return web.json_response({"problems": malformed}, status=400)

        host = await asyncio.to_thread(sysinfo.collect)
        report = settings_card.collect(slots, host, project_name=body.get("project_name"))
        try:
            png = await asyncio.to_thread(settings_card.render_png, report, body.get("theme") or "dark")
        except Exception as exc:  # noqa: BLE001 -- a bad font/Pillow install must not 500 opaquely
            return web.json_response({"problems": [f"could not render the card: {exc}"]}, status=500)
        return web.Response(body=png, content_type="image/png")


    # --- keeping the install alive -------------------------------------------
    # Update, switch and restart are the app server's own routes; only requirements and the git status are answered here.

    @routes.post(P + "/api/requirements")
    async def _requirements(_req):
        """Install the requirements that are missing, and only those. Its own route so Update can run it
        when the code itself cannot move (local changes, no network). Refused during a generation: pip
        under a running venv is how an install breaks a working one."""
        async with _git_lock:
            result = await asyncio.to_thread(update_mod.install_requirements)
        return web.json_response(result)

    @routes.get(P + "/api/git/status")
    async def _git_status(req):
        # `?remote=0` answers from the checkout alone. The fetch is the only part
        # that touches the network and so the only part that can hang; the app
        # asks without it first so it has something to draw.
        #
        # `remote=1` runs its own `git fetch` -- a real mutation of this
        # checkout's refs, same as pull/checkout/rollback -- so it shares their
        # lock. Without it, opening this window mid-update raced two `git fetch`
        # invocations against the same repo, which can interleave writes to
        # FETCH_HEAD and produce a "cannot fast-forward to multiple branches"
        # failure, or a false "you have local commits at risk" refusal, that had
        # nothing to do with either fetch's own branch.
        remote = req.query.get("remote", "1") not in ("0", "false", "no")
        async with _git_lock:
            payload = await asyncio.to_thread(update_mod.status, remote=remote)
        payload["restart_pending"] = False
        return web.json_response(payload)


    @routes.get(P + "/api/probe")
    async def _probe(req):
        """Which model family a checkpoint file is, before anything loads it.

        Reads a safetensors header off disk -- to_thread because that is
        real (if small) file I/O -- and asks every installed model module
        whether the tensor names are its own. Nothing here names a family:
        that answer comes back from whichever module claimed it.
        """
        filename = (req.query.get("file") or "").strip()
        if not filename:
            return web.json_response(
                {"problems": ["which file is named by ?file="]}, status=400)
        path = probe_mod.resolve_diffusion_model(filename)
        if path is None:
            return web.json_response({
                "module": None, "title": None, "detected": False,
                "reason": f"{filename}: not found in the models folders",
            })
        payload = await asyncio.to_thread(probe_mod.detect, path)
        return web.json_response(payload)

    @routes.get(P + "/api/temp")
    async def _temp(req):
        """Transient outputs, newest first. Walking a directory is filesystem
        work, so it goes off the loop like everything else here."""
        import asyncio
        try:
            limit = int(req.query.get("limit", temp_files.MAX_FILES))
        except (TypeError, ValueError):
            limit = temp_files.MAX_FILES
        where = "output" if req.query.get("where") == "output" else "temp"
        return web.json_response(await asyncio.to_thread(temp_files.listing, limit, where))

    @routes.post(P + "/api/temp/delete")
    async def _temp_delete(req):
        """Delete one saved or temp media file: {"where", "filename", "subfolder"}."""
        import asyncio
        try:
            body = await req.json()
        except ValueError:
            body = None
        if not isinstance(body, dict) or body.get("where") not in ("temp", "output"):
            return web.json_response({"detail": "Say which folder: temp or output."}, status=400)
        out = await asyncio.to_thread(temp_files.delete, body.get("filename"), body.get("subfolder") or "", body["where"])
        return web.json_response(out, status=200 if out["deleted"] else 400)

    # ── projects ──────────────────────────────────────────────────────────
    # What the timeline IS. A run produces one clip; a project is the ordered
    # list of them the user is making, and the only part of the app that has to
    # survive a reload.

    async def _body(req):
        """The request's JSON object, or None. A body that is not an object is
        not a project edit -- `[]` and `"x"` both reach `.get` otherwise."""
        try:
            data = await req.json()
        except Exception:  # noqa: BLE001 - a malformed body is the caller's
            return None
        return data if isinstance(data, dict) else None

    @routes.get(P + "/api/projects")
    async def _projects_list(_req):
        return web.json_response({"projects": projects.listing()})

    @routes.post(P + "/api/projects")
    async def _projects_create(req):
        body = await _body(req) or {}
        return web.json_response(projects.create(body.get("name")).to_dict())

    @routes.get(P + "/api/projects/{pid}")
    async def _projects_get(req):
        found = projects.get(req.match_info["pid"])
        if found is None:
            return web.json_response({"problems": ["no such project"]}, status=404)
        return web.json_response(found.to_dict())

    @routes.put(P + "/api/projects/{pid}")
    async def _projects_save(req):
        pid = req.match_info["pid"]
        body = await _body(req)
        if body is None:
            return web.json_response({"problems": ["expected a project object"]}, status=400)
        before = projects.get(pid)
        if before is None:
            return web.json_response({"problems": ["no such project"]}, status=404)
        # The id comes from the URL, never the body: a PUT that names its own
        # target is a PUT that can write over a different project.
        saved = projects.save(projects.Project.from_dict({**body, "id": pid}))
        if saved.num_frames_per_scene != before.num_frames_per_scene:           # the Log keeps it: a length that changed on its own can be placed beside what else was going on
            log.info("projects", f"{saved.name or pid}: length changed from {before.num_frames_per_scene} to {saved.num_frames_per_scene} frames (saved from the page)")
        return web.json_response(saved.to_dict())

    @routes.delete(P + "/api/projects/{pid}")
    async def _projects_delete(req):
        if not projects.delete(req.match_info["pid"]):
            return web.json_response({"problems": ["no such project"]}, status=404)
        return web.json_response({"deleted": True})

    @routes.post(P + "/api/projects/import")
    async def _projects_import(req):
        body = await _body(req)
        if body is None or "scenes" not in body:
            return web.json_response(
                {"problems": ["that does not look like a project file"]}, status=400)
        # Never the id in the file: a project imported twice, or imported on
        # the machine it came from, must land as its OWN project -- an id that
        # happens to match one already here would overwrite it on save.
        body = {**body, "id": None}
        # from_dict() itself is lenient by design -- everything it cannot make
        # sense of degrades to a safe default rather than raising, matching
        # every other project load. Only save()'s own disk I/O can actually
        # fail here, and that is not the file's fault: calling it "invalid"
        # sends someone to inspect their JSON when the real problem is on this
        # end (disk full, permissions).
        try:
            saved = projects.save(projects.Project.from_dict(body))
        except Exception as exc:  # noqa: BLE001
            log.broke("project import", exc, doing="saving the imported project")
            return web.json_response(
                {"problems": [f"could not save the imported project: {exc}"]}, status=500)
        return web.json_response(saved.to_dict())

    @routes.get(P + "/api/projects/{pid}/download")
    async def _projects_download(req):
        found = projects.get(req.match_info["pid"])
        if found is None:
            return web.json_response({"problems": ["no such project"]}, status=404)
        safe = "".join(c if c.isalnum() or c in "._- " else "_" for c in found.name).strip()[:64]
        return web.json_response(
            found.to_dict(),
            headers={"Content-Disposition":
                     f'attachment; filename="{safe or found.id}.funui_project.json"'})

    # ── media ─────────────────────────────────────────────────────────────
    # Files the user brought IN, as opposed to something a run produced. A
    # reference image today; whatever a model module wires a reference input
    # to tomorrow. Kept apart from projects (its own store, its own ids).
    @routes.get(P + "/api/media")
    async def _media_list(_req):
        return web.json_response({"media": media.listing()})

    @routes.post(P + "/api/media")
    async def _media_upload(req):
        if not req.content_type or not req.content_type.startswith("multipart/"):
            return web.json_response(
                {"problems": ["expected a multipart upload"]}, status=400)
        saved, problems = [], []
        reader = await req.multipart()
        while True:
            part = await reader.next()
            if part is None:
                break
            if not part.filename:
                continue  # a form field that is not a file
            # 1MB reads (the default is 8KB: thousands of loop turns for a clip) and a
            # stop at the limit, so a too-big file is refused without buffering all of it
            buf = bytearray()
            while True:
                chunk = await part.read_chunk(1024 * 1024)
                if not chunk:
                    break
                buf += chunk
                if len(buf) > media.MAX_BYTES:
                    break
            data = bytes(buf)
            try:
                # to_thread: writing a big clip must not stall the app server's one event loop
                saved.append(await asyncio.to_thread(media.save_upload, part.filename, data))
            except ValueError as exc:
                problems.append(f"{part.filename}: {exc}")
        if not saved and problems:
            return web.json_response({"problems": problems}, status=400)
        return web.json_response({"media": saved, "problems": problems})

    @routes.post(P + "/api/mirror/media")
    async def _media_mirror(req):
        """A copy of a media file under the id another FunUI gave it: how a remote machine receives what the local project holds.
        Multipart: an `id` field, then the file. Answers with whether it is held now."""
        reader = await req.multipart()
        mid, saved = None, False
        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name == "id":
                mid = (await part.text()).strip()
            elif part.filename:
                if media.get(mid or ""):
                    await part.release()
                    saved = True
                    continue
                data = bytes(await part.read(decode=False))
                try:
                    await asyncio.to_thread(media.save_upload, part.filename, data, None, mid)
                    saved = True
                except ValueError as exc:
                    return web.json_response({"problems": [str(exc)]}, status=400)
        return web.json_response({"held": bool(saved and mid and media.get(mid))})

    @routes.get(P + "/api/media/{mid}/file")
    async def _media_file(req):
        path = media.path_for(req.match_info["mid"])
        if path is None:
            return web.json_response({"problems": ["no such media"]}, status=404)
        # FileResponse, not a hand-read body: it answers Range requests on its
        # own, which is what lets a <video> scrub an imported clip instead of
        # re-downloading it whole on every seek.
        item = media.get(req.match_info["mid"]) or {}
        name = str(item.get("name") or path.name)
        if not name.lower().endswith(path.suffix.lower()):
            name += path.suffix
        from urllib.parse import quote
        return web.FileResponse(path, headers={
            "Content-Type": media.content_type(req.match_info["mid"]),
            # "Save video as" names the file from this; the route itself ends in /file
            "Content-Disposition": f"inline; filename*=UTF-8''{quote(name)}"})

    # Composer ▸ Files: FunUI's own library files on disk, to see and delete (v4 had it). Only these names: no path reaches here.
    library = lambda: {f.name: f for f in (config.SHORTCUTS_FILE, config.SHORTCUT_CATEGORIES_FILE, config.REVOLVER_FILE, config.MARKERS_FILE)}

    @routes.get(P + "/api/files")
    async def _files(_req):
        rows = []
        for name, f in library().items():
            try:
                rows.append({"name": name, "size": f.stat().st_size})
            except OSError:
                pass                                    # not written yet
        return web.json_response({"dir": str(config.ROOT), "files": rows})

    @routes.delete(P + "/api/files/{name}")
    async def _file_delete(req):
        f = library().get(req.match_info["name"])
        if f is None:
            return web.json_response({"why": "not a FunUI library file"}, status=404)
        f.unlink(missing_ok=True)
        return await _files(req)

    @routes.get(P + "/api/media/{mid}/thumb")
    async def _media_thumb(req):
        # to_thread: an ffmpeg frame grab, which must never run on the app server's one event loop
        thumb = await asyncio.to_thread(media.thumb_path_for, req.match_info["mid"])
        if thumb is None:
            return web.json_response({"problems": ["no thumbnail"]}, status=404)
        return web.FileResponse(thumb, headers={"Content-Type": "image/jpeg",
                                                "Cache-Control": "public, max-age=31536000, immutable"})

    @routes.patch(P + "/api/media/{mid}")
    async def _media_rename(req):
        body = await _body(req) or {}
        try:
            entry = media.get(req.match_info["mid"])
            if entry is not None and "subject" in body:
                entry = media.set_subject(req.match_info["mid"], body.get("subject"))
            if entry is not None and "name" in body:
                entry = media.rename(req.match_info["mid"], body.get("name"))
        except ValueError as exc:
            return web.json_response({"problems": [str(exc)]}, status=400)
        if entry is None:
            return web.json_response({"problems": ["no such media"]}, status=404)
        return web.json_response({"media": entry})

    @routes.delete(P + "/api/media/{mid}")
    async def _media_delete(req):
        if not media.delete(req.match_info["mid"]):
            return web.json_response({"problems": ["no such media"]}, status=404)
        return web.json_response({"deleted": True})

    # ── shortcuts ─────────────────────────────────────────────────────────
    # A trigger -> replacement text library, global across every project --
    # see core/shortcuts.py. CRUD here; the expansion itself is stateless
    # (below), not tied to saving or loading a shortcut.

    def _library():
        return web.json_response({"shortcuts": [s.to_dict() for s in shortcuts_mod.listing()],
                                  "categories": shortcuts_mod.categories()})

    @routes.get(P + "/api/shortcuts")
    async def _shortcuts_list(_req):
        return _library()

    @routes.post(P + "/api/shortcuts")
    async def _shortcuts_save(req):
        body = await _body(req)
        if body is None:
            return web.json_response({"problems": ["a shortcut is a JSON object"]}, status=400)
        original_name = body.get("original_name")
        try:
            shortcuts_mod.save(body, original_name if isinstance(original_name, str) else None)
        except ValueError as exc:
            return web.json_response({"problems": [str(exc)]}, status=400)
        return _library()

    @routes.delete(P + "/api/shortcuts/{name}")
    async def _shortcuts_delete(req):
        shortcuts_mod.delete(req.match_info["name"])
        return _library()

    @routes.post(P + "/api/shortcuts/clear")
    async def _shortcuts_clear(_req):
        shortcuts_mod.clear()
        return _library()

    @routes.post(P + "/api/shortcuts/category")
    async def _shortcuts_category(req):
        body = await _body(req)
        if body is None:
            return web.json_response({"problems": ["send {category, sub_category}"]}, status=400)
        try:
            shortcuts_mod.add_category(body.get("category"), body.get("sub_category") or "")
        except ValueError as exc:
            return web.json_response({"problems": [str(exc)]}, status=400)
        return _library()

    @routes.post(P + "/api/shortcuts/find")
    async def _shortcuts_find(req):
        body = await _body(req)
        if body is None:
            return web.json_response({"problems": ["send {find, match_case}"]}, status=400)
        try:
            return web.json_response(shortcuts_mod.find_replace(body.get("find"), None, body.get("match_case") is True,
                                                                              whole_words=body.get("whole_words") is True))
        except ValueError as exc:
            return web.json_response({"problems": [str(exc)]}, status=400)

    @routes.post(P + "/api/shortcuts/replace")
    async def _shortcuts_replace(req):
        # apply false is the preview: the same answer, nothing written.
        body = await _body(req)
        if body is None or not isinstance(body.get("replace"), str):
            return web.json_response({"problems": ["send {find, replace, match_case, apply}"]}, status=400)
        try:
            done = shortcuts_mod.find_replace(body.get("find"), body["replace"], body.get("match_case") is True,
                                              body.get("apply") is True, whole_words=body.get("whole_words") is True)
        except ValueError as exc:
            return web.json_response({"problems": [str(exc)]}, status=400)
        return web.json_response(dict(json.loads(_library().text), **done))

    PHRASES_SHOWN = 200

    @routes.get(P + "/api/shortcuts/phrases")
    async def _shortcuts_phrases(_req):
        rows = await asyncio.to_thread(shortcuts_mod.common_phrases)       # a big library takes seconds: not on the server's loop
        return web.json_response({"phrases": rows[:PHRASES_SHOWN], "total": len(rows)})

    @routes.get(P + "/api/shortcuts/revolver")
    async def _revolver_get(_req):
        return web.json_response(shortcuts_mod.revolver_settings())

    @routes.post(P + "/api/shortcuts/revolver")
    async def _revolver_set(req):
        body = await _body(req)
        if body is None:
            return web.json_response({"problems": ["send {enabled, random}"]}, status=400)
        return web.json_response(
            shortcuts_mod.set_revolver_settings(body.get("enabled"), body.get("random")))

    @routes.get(P + "/api/shortcuts/suggestion_stats")
    async def _suggestion_stats(_req):
        return web.json_response(await asyncio.to_thread(suggestions.stats))

    @routes.get(P + "/api/shortcuts/export")
    async def _shortcuts_export(_req):
        return web.Response(
            text=json.dumps(shortcuts_mod.export_payload(), indent=2), content_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="funui_shortcuts.json"'})

    @routes.post(P + "/api/shortcuts/import")
    async def _shortcuts_import(req):
        body = await _body(req)
        if body is None or "data" not in body:
            return web.json_response({"problems": ["send {data, mode}"]}, status=400)
        try:
            n = shortcuts_mod.import_payload(body["data"], body.get("mode") or "merge")
        except ValueError as exc:
            return web.json_response({"problems": [str(exc)]}, status=400)
        lib = json.loads(_library().text)
        lib["imported"] = n
        return web.json_response(lib)

    # ── story ─────────────────────────────────────────────────────────────
    # All scenes as one box, cut by marker words -- see core/story.py. Split
    # and join live here, not in the browser, so there is one implementation.

    @routes.get(P + "/api/story/markers")
    async def _story_markers(_req):
        return web.json_response({"markers": story.markers()})

    @routes.post(P + "/api/story/markers")
    async def _story_markers_save(req):
        try:
            body = await req.json()
        except Exception:  # noqa: BLE001
            return web.json_response({"problems": ["that is not JSON"]}, status=400)
        try:
            saved = story.save_markers(body.get("markers") if isinstance(body, dict) else None)
        except ValueError as exc:
            return web.json_response({"problems": [str(exc)]}, status=400)
        return web.json_response({"markers": saved})

    @routes.post(P + "/api/story/split")
    async def _story_split(req):
        try:
            body = await req.json()
        except Exception:  # noqa: BLE001
            return web.json_response({"problems": ["that is not JSON"]}, status=400)
        if not isinstance(body, dict) or not isinstance(body.get("text", ""), str):
            return web.json_response({"problems": ["send {text: string}"]}, status=400)
        return web.json_response({"scenes": story.split(body.get("text", ""))})

    @routes.post(P + "/api/story/join")
    async def _story_join(req):
        try:
            body = await req.json()
        except Exception:  # noqa: BLE001
            return web.json_response({"problems": ["that is not JSON"]}, status=400)
        scenes = body.get("scenes") if isinstance(body, dict) else None
        if not isinstance(scenes, list) or not all(isinstance(x, str) for x in scenes):
            return web.json_response({"problems": ["send {scenes: [string, ...]}"]}, status=400)
        return web.json_response({"text": story.join(scenes)})

    @routes.post(P + "/api/prompt/expand")
    async def _prompt_expand(req):
        """What a scene's typed text becomes at generation: anchor + shortcuts
        + $variables + postfix, applied here rather than client-side so the
        library and the algorithm have exactly one implementation. Stateless
        -- everything it needs travels in the body -- for the same reason
        /api/pipeline is: this runs for a preview as freely as for a real run,
        and neither should require a project to exist on the server's disk."""
        try:
            body = await req.json()
        except Exception:  # noqa: BLE001
            return web.json_response({"problems": ["that is not JSON"]}, status=400)
        if not isinstance(body, dict):
            return web.json_response(
                {"problems": [f"a request is an object, not a {type(body).__name__}"]}, status=400)
        variables = body.get("variables")
        seed = body.get("seed")
        expanded = await asyncio.to_thread(
            prompt_build.build,
            body.get("text") or "",
            anchor=body.get("anchor") or "",
            postfix=body.get("postfix") or "",
            postfix_enabled=body.get("postfix_enabled") is not False,
            variables=variables if isinstance(variables, list) else None,
            seed=seed if isinstance(seed, int) and not isinstance(seed, bool) else 0,
            commit=body.get("commit") is True,
            shot_numbers=body.get("shot_numbers") is True,
        )
        out = {"text": expanded}
        if body.get("parts") is True:              # the enhancer's "only my own text" mode: where the anchor and postfix sit
            out["parts"] = await asyncio.to_thread(
                prompt_build.build_parts, body.get("text") or "", anchor=body.get("anchor") or "",
                postfix=body.get("postfix") or "", postfix_enabled=body.get("postfix_enabled") is not False,
                variables=variables if isinstance(variables, list) else None,
                seed=seed if isinstance(seed, int) and not isinstance(seed, bool) else 0,
                shot_numbers=body.get("shot_numbers") is True)
        return web.json_response(out)

    @routes.get(P + "/api/log/fun")
    async def _log(req):
        level = req.query.get("level") or None
        try:
            limit = int(req.query.get("limit", log.HISTORY))
        except ValueError:
            limit = log.HISTORY
        return web.json_response({"levels": list(log.LEVELS),
                                  "records": log.history(level, limit)})

    @routes.get(P + "/app/{tail:.*}")
    async def _app_asset(req):
        return _serve_under(req, config.APP_DIR, config.APP_EXTS)

    @routes.get(P + "/")
    async def _index(req):
        # The frontend: app/ui.
        page = static.index_page(config.APP_DIR / "ui", P + "/app/ui", config.APP_EXTS)
        if page.status == 200 and req.headers.get("If-None-Match") == page.headers["ETag"]:
            return web.Response(status=304, headers=page.headers)
        return _respond(page)

    @routes.get(P)
    async def _index_bare(_req):
        raise web.HTTPFound(P + "/")

    if prefix is None:
        # Bookmarks from before the rename (FunPack lived at /funpack/).
        @routes.get(config.LEGACY_PREFIX)
        @routes.get(config.LEGACY_PREFIX + "/")
        async def _legacy_index(_req):
            raise web.HTTPFound(P + "/")

    return routes
