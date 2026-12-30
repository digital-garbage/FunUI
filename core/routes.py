"""The app server's routes for projects, media, shortcuts, story markers, temp files and the install status.

`register()` takes the route table, so the real routes can be mounted on a throwaway app in a test. The handlers are
thin adapters over pure functions in `serve`.
"""

import asyncio
import json
import os
import tempfile

from . import (config, jobs, log, media,
               project_videos,
               projects,
               prompt_build,
               shortcuts as shortcuts_mod,
               suggestions,
               story,
               temp_files,
               update as update_mod,
               registry as registry_mod, serve as static)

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


def register(routes, prefix=None):
    """Attach FunUI's routes to an aiohttp route table."""
    P = config.UI_PREFIX if prefix is None else prefix

    # Every git job (the status fetch, requirements, and the client's pull, checkout and rollback) runs under update_mod.GIT_LOCK, so two
    # requests never run two git subprocesses on the same working tree at once.

    from . import envelope_http
    envelope_http.register(routes, P)



    # A module's own routes live under its id, so two modules can never collide
    # and turning one off takes its routes with it on the next start.
    for spec, mount in modules().providers("routes"):
        try:
            mount(routes, f"{P}/api/m/{spec.id}", web)
        except Exception as exc:  # noqa: BLE001
            _provider_failed(f"{spec.id}.routes", exc)

    # --- keeping the install alive -------------------------------------------
    # Update, switch and restart are the app server's own routes; only requirements and the git status are answered here.

    @routes.post(P + "/api/requirements")
    async def _requirements(_req):
        """Install the requirements that are missing, and only those. Its own route so Update can run it
        when the code itself cannot move (local changes, no network). The Update dialog runs it first and
        then the code update, which stops a running generation."""
        result = await asyncio.to_thread(update_mod.serialised, update_mod.install_requirements)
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
        payload = await asyncio.to_thread(update_mod.serialised, update_mod.status, remote=remote)
        payload["making"] = jobs.busy()                                  # lost with the restart an update ends in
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

    def _unwritten(exc, name):
        """The disk refused a project: the reason goes to the page and into the Log."""
        why = f"{exc.strerror or exc}."
        log.warning("projects", f"{name} could not be written: {why}")
        return web.json_response({"problems": [why]}, status=500)

    @routes.get(P + "/api/projects")
    async def _projects_list(_req):
        return web.json_response({"projects": projects.listing()})

    @routes.post(P + "/api/projects")
    async def _projects_create(req):
        body = await _body(req) or {}
        try:
            return web.json_response(projects.create(body.get("name")).to_dict())
        except OSError as exc:
            return _unwritten(exc, body.get("name") or "the new project")

    @routes.get(P + "/api/projects/{pid}")
    async def _projects_get(req):
        found = projects.get(req.match_info["pid"])
        if found is None:
            return web.json_response({"problems": ["no such project"]}, status=404)
        await asyncio.to_thread(project_videos.restore, found)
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
        # Another window saved since this page read the project: it gets that newer copy, joins its own changes and saves again.
        if "updated_at" in body and body["updated_at"] != before.updated_at:
            return web.json_response({"problems": ["Another window saved this project meanwhile."], "project": before.to_dict()}, status=409)
        # The id comes from the URL, never the body: a PUT that names its own
        # target is a PUT that can write over a different project.
        try:
            saved = projects.save(projects.Project.from_dict({**body, "id": pid}))
        except OSError as exc:
            return _unwritten(exc, body.get("name") or pid)
        if saved.num_frames_per_scene != before.num_frames_per_scene:           # the Log keeps it: a length that changed on its own can be placed beside what else was going on
            log.info("projects", f"{saved.name or pid}: length changed from {before.num_frames_per_scene} to {saved.num_frames_per_scene} frames (saved from the page)")
        project_videos.touch(saved)
        return web.json_response(saved.to_dict())

    @routes.delete(P + "/api/projects/{pid}")
    async def _projects_delete(req):
        if not projects.delete(req.match_info["pid"]):
            return web.json_response({"problems": ["no such project"]}, status=404)
        await asyncio.to_thread(project_videos.forget, req.match_info["pid"])
        return web.json_response({"deleted": True})

    @routes.get(P + "/api/projects/{pid}/videos-file")
    async def _projects_videos(req):
        """What a videos file of this project would hold; with `?download=1` the file itself, made while it is sent."""
        found = projects.get(req.match_info["pid"])
        if found is None:
            return web.json_response({"problems": ["no such project"]}, status=404)
        doc = found.to_dict()
        if req.query.get("download") != "1":
            files, _entries, gone = await asyncio.to_thread(project_videos.files_of, doc)
            return web.json_response({"files": len(files), "size": await asyncio.to_thread(project_videos.size_of, files), "missing": gone,
                                      "beside": str(project_videos.beside(found.id))})
        safe = "".join(c if c.isascii() and (c.isalnum() or c in "._- ") else "_" for c in found.name).strip()[:64]
        answer = web.StreamResponse(headers={"Content-Type": "application/zip", "Cache-Control": "no-store",
                                             "Content-Disposition": f'attachment; filename="{safe or found.id}.videos.zip"'})
        await answer.prepare(req)
        loop = asyncio.get_running_loop()

        class Out:                                     # what the zip writes goes to the browser, a megabyte at a time
            def __init__(self):
                self.kept = bytearray()

            def write(self, data):
                self.kept += data
                if len(self.kept) >= project_videos.BLOCK:
                    self.flush()
                return len(data)

            def flush(self):
                if self.kept:
                    data, self.kept = bytes(self.kept), bytearray()
                    asyncio.run_coroutine_threadsafe(answer.write(data), loop).result()

        out = Out()

        def work():
            project_videos.write(doc, out)
            out.flush()
        await asyncio.to_thread(work)
        await answer.write_eof()
        return answer

    @routes.post(P + "/api/projects/import-videos")
    async def _projects_import_videos(req):
        """Take a videos file (the zip, as the raw request body): its files go into place, the project in it is given back for the page to open."""
        fd, tmp = tempfile.mkstemp(suffix=".zip")
        try:
            with os.fdopen(fd, "wb") as out:
                async for chunk in req.content.iter_chunked(project_videos.BLOCK):
                    await asyncio.to_thread(out.write, chunk)
            return web.json_response(await asyncio.to_thread(project_videos.take_in, tmp, req.query.get("alone") != "0"))
        except ValueError as exc:
            return web.json_response({"problems": [str(exc)]}, status=400)
        except OSError as exc:
            return web.json_response({"problems": [f"The videos could not be written: {exc.strerror or exc}"]}, status=507)
        finally:
            os.unlink(tmp)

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
            read = projects.Project.from_dict(body)
            unread = projects.lost(body, read)
            saved = projects.save(read)
        except Exception as exc:  # noqa: BLE001
            log.broke("project import", exc, doing="saving the imported project")
            return web.json_response(
                {"problems": [f"could not save the imported project: {exc}"]}, status=500)
        return web.json_response({**saved.to_dict(), **({"unread": unread} if unread else {})})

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
        return web.json_response({"media": await asyncio.to_thread(media.listing)})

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
                if saved[-1]["kind"] in ("image", "video") and not saved[-1]["width"]:
                    problems.append(f"{part.filename} was added, but no picture could be read from it: it may be cut off, or something else under this name.")
                elif saved[-1]["kind"] == "audio" and not saved[-1].get("sound"):
                    problems.append(f"{part.filename} was added, but no sound could be read from it: it may be cut off, or something else under this name.")
            except ValueError as exc:
                problems.append(f"{part.filename}: {exc}")
            except OSError as exc:                 # a full or read-only disk
                problems.append(f"{part.filename}: could not be saved on this computer ({exc.strerror or exc})")
        if not saved and problems:
            return web.json_response({"problems": problems}, status=400)
        return web.json_response({"media": saved, "problems": problems})

    @routes.post(P + "/api/media/extract-audio")
    async def _media_extract_audio(req):
        from .video_pipe import ClipError
        from subprocess import TimeoutExpired

        try:
            source = await req.json()
            if not isinstance(source, dict):
                raise ValueError("Choose a video to separate its audio.")
            item = await asyncio.to_thread(media.extract_audio, source)
        except (ValueError, OSError, ClipError) as exc:
            return web.json_response({"detail": str(exc)}, status=400)
        except TimeoutExpired:
            return web.json_response({"detail": "Extracting audio timed out."}, status=400)
        return web.json_response({"media": item})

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

    @routes.get(P + "/api/media/{mid}/seconds")
    async def _media_seconds(req):
        if media.path_for(req.match_info["mid"]) is None:
            return web.json_response({"problems": ["no such media"]}, status=404)
        return web.json_response({"seconds": await asyncio.to_thread(media.seconds, req.match_info["mid"])})

    # Composer ▸ Files: FunUI's own library files on disk, to see and delete. Only these names: no path reaches here.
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
            if entry is not None and "tags" in body:
                entry = media.set_tags(req.match_info["mid"], body.get("tags"))
            if entry is not None and body.get("bin") is True:
                entry = media.to_bin(req.match_info["mid"], body.get("name"))
            elif entry is not None and "name" in body:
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
    # lives here, not in the browser, so there is one implementation (the browser joins on its own).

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
        out = {}
        if body.get("parts") is True:              # the enhancer's "only my own text" mode: where the anchor and postfix sit. Read before a real run moves the revolver on
            out["parts"] = await asyncio.to_thread(
                prompt_build.build_parts, body.get("text") or "", anchor=body.get("anchor") or "",
                postfix=body.get("postfix") or "", postfix_enabled=body.get("postfix_enabled") is not False,
                variables=variables if isinstance(variables, list) else None,
                seed=seed if isinstance(seed, int) and not isinstance(seed, bool) else 0,
                shot_numbers=body.get("shot_numbers") is True)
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
        out["text"] = expanded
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
