"""Render: playing, previewing, exporting and finishing the clips on the timeline.

Everything between "a clip was generated" and "a file you can keep": serving a render
so a browser can seek in it, the cut and turned copy of a clip that plays backwards,
exporting a selection, and the final stitch with its seams, effects, audio and
overlays. It runs inside the app on the files the backend sent; the ffmpeg parts are tested against real ffmpeg.
"""

from ..._core import log_policy

import asyncio
import os
import time

from ..._core import jobs, log, media, projects
from . import files, library, serving, stitch

try:
    from aiohttp import web
except Exception:                                  # noqa: BLE001 -- tests without aiohttp
    web = None

ID = "render"
TITLE = "Render"
STAGE = "post"
CATEGORY = "post"
STATUS = "experimental"


def routes(table, base, web):
    def project_of(req):
        found = projects.get(req.match_info["pid"])
        if found is None:
            raise web.HTTPNotFound(reason="No such project.")
        return found

    async def body_of(req):
        try:
            body = await req.json()
        except Exception:                          # noqa: BLE001
            return {}
        return body if isinstance(body, dict) else {}

    def bad(detail, status=400):
        return web.json_response({"detail": detail}, status=status)

    @table.get(base + "/result")
    async def _result(req):
        return await serving.result(req)

    @table.post(base + "/gone")
    async def _gone(req):
        body = await body_of(req)
        return web.json_response(await asyncio.to_thread(serving.gone, body.get("media")))

    @table.get(base + "/poster")
    async def _poster(req):
        return await serving.poster(req)

    @table.get(base + "/peaks")
    async def _peaks(req):
        return web.json_response(await asyncio.to_thread(serving.peaks, dict(req.query)))

    @table.get(base + "/projects/{pid}/preview-segment/{scene_id}")
    async def _segment(req):
        return await serving.segment(req, project_of(req))

    @table.post(base + "/projects/{pid}/last-frame")
    async def _last_frame(req):
        proj = project_of(req)
        body = await body_of(req)
        scene_id = body.get("scene_id")
        if not isinstance(scene_id, str) or not scene_id:
            return bad("Send {scene_id}.")
        render = body.get("render") if isinstance(body.get("render"), dict) and isinstance((body["render"].get("media") or None), dict) else None
        window = serving.query_window({"dur": body.get("dur"), "src_in": body.get("src_in")})
        at = body.get("at")
        if at is not None and (isinstance(at, bool) or not isinstance(at, (int, float)) or not 0 <= at <= 1):
            return bad("`at` is how far into the clip, 0 to 1.")
        try:
            return web.json_response(await asyncio.to_thread(serving.last_frame, proj, scene_id, render, window, bool(body.get("reverse")), at))
        except KeyError as exc:
            return bad(f"No render for this scene ({exc}).", 404)
        except (files.ClipError, ValueError, OSError) as exc:
            return bad(str(exc), 502)

    @table.post(base + "/projects/{pid}/tail")
    async def _tail(req):
        proj = project_of(req)
        body = await body_of(req)
        scene_id = body.get("scene_id")
        if not isinstance(scene_id, str) or not scene_id:
            return bad("Send {scene_id}.")
        frames = body.get("frames")
        if isinstance(frames, bool) or not isinstance(frames, (int, float)) or not 1 <= frames < float("inf"):
            return bad("`frames` is how many pictures to carry (1 or more).")
        video, audio = bool(body.get("video")), bool(body.get("audio"))
        if not (video or audio):
            return bad("Ask for `video`, `audio` or both.")
        at_fps = body.get("at_fps")
        if at_fps is not None and (type(at_fps) is not int or not 1 <= at_fps <= 120):
            return bad("`at_fps` must be a whole number from 1 to 120.")
        render = body.get("render") if isinstance(body.get("render"), dict) and isinstance((body["render"].get("media") or None), dict) else None
        window = serving.query_window({"dur": body.get("dur"), "src_in": body.get("src_in")})
        try:
            return web.json_response(await asyncio.to_thread(serving.tail, proj, scene_id, render, window, bool(body.get("reverse")), int(frames), video, audio,
                                                            at_fps=at_fps, mute_video=body.get("mute_video") is True))
        except KeyError as exc:
            return bad(f"No render for this scene ({exc}).", 404)
        except (files.ClipError, ValueError, OSError) as exc:
            return bad(str(exc), 502)

    @table.post(base + "/projects/{pid}/carry-log")
    async def _carry_log(req):
        """The Log's record that a carried last frame went into a reference slot (the page knows the slot; the node does not)."""
        proj = project_of(req)
        body = await body_of(req)
        scene_id, mid, ref = body.get("scene_id"), body.get("media_id"), body.get("reference")
        if not isinstance(scene_id, str) or not media.is_id(mid) or isinstance(ref, bool) or not isinstance(ref, int) or ref < 1:
            return bad("Send {scene_id, media_id, reference}.")
        entry = media.get(mid) or {}
        log_policy.detail(log, "Continuity", f"last frame of the clip before scene {projects.safe_part(scene_id)[:40]} ({proj.id[:8]}) -> reference {ref}: {entry.get('name', mid)} [{mid}]")
        return web.json_response({"ok": True})

    @table.post(base + "/jobs/{job}/stop")
    async def _stop_job(req):
        """Stop a job that checks for it (Upscale, Interpolate); a render or an export runs to its end."""
        return web.json_response({"stopped": jobs.stop(req.match_info["job"])})

    @table.get(base + "/library")
    async def _library(_req):
        return web.json_response(library.payload())

    @table.post(base + "/projects/{pid}/render")
    async def _render(req):
        proj = project_of(req)
        body = await body_of(req)
        clips = body.get("clips")
        clips = clips if isinstance(clips, list) else []
        if not clips and not stitch.has_graphics(proj):
            return bad("Nothing to render: add overlays, audio, or generated clips.")
        job = jobs.new()
        _under_way[proj.id] = job
        asyncio.create_task(jobs.run(job, _made_and_kept, stitch.render, proj, clips, body.get("real_fps") is True, body.get("sound_only") is True, body.get("size"), error=stitch.RenderError))
        return web.json_response({"job_id": job})

    @table.get(base + "/projects/{pid}/render")
    async def _render_under_way(req):
        """The render of this project that still runs, so a page that was loaded again shows it."""
        job = _under_way.get(project_of(req).id)
        running = job and (jobs.get(job) or {}).get("state") in ("queued", "running")
        return web.json_response({"job_id": job if running else None})

    @table.get(base + "/projects/{pid}/render/{job}")
    async def _render_status(req):
        project_of(req)
        job = jobs.get(req.match_info["job"])
        return web.json_response(job) if job else bad("Render job not found.", 404)

    @table.post(base + "/projects/{pid}/export-clips")
    async def _export_clips(req):
        project_of(req)
        clips = (await body_of(req)).get("clips")
        if not isinstance(clips, list) or not clips:
            return bad("Nothing to export.")
        job = jobs.new()
        asyncio.create_task(jobs.run(job, _made_and_kept, stitch.concat, clips, error=stitch.RenderError))
        return web.json_response({"job_id": job})

    @table.get(base + "/projects/{pid}/export-clips/{job}")
    async def _export_status(req):
        project_of(req)
        job = jobs.get(req.match_info["job"])
        return web.json_response(job) if job else bad("Export job not found.", 404)

    @table.post(base + "/import-clip")
    async def _import_clip(req):
        body = await body_of(req)
        clip = body.get("clip")
        if not isinstance(clip, dict) or not (clip.get("bin_media_ref") or clip.get("filename")):
            return bad("Missing clip source.")
        try:
            entry = await asyncio.to_thread(_keep, clip, str(body.get("name") or "").strip())
        except (files.ClipError, stitch.RenderError) as exc:
            return bad(str(exc), 400)
        except ValueError as exc:
            return bad(str(exc), 400)
        except OSError as exc:                                     # a full or read-only disk
            return bad(_not_saved(clip, exc), 507)
        return web.json_response({"media": entry})


_under_way: dict[str, str] = {}          # project id -> its last render job


def _keep(clip: dict, name: str = "") -> dict:
    """Copy a clip or a finished render into the media bin, under Exports. -> its entry. Blocking."""
    sound = str(clip.get("filename") or "").lower().endswith(".m4a")
    if not name:            # no name given: a hash of which video it is, as every other saved render gets (never the project's name)
        name = serving.saved_name("|".join(str(clip.get(k) or "") for k in ("bin_media_ref", "type", "subfolder", "filename", "in", "dur")), ".m4a" if sound else ".mp4")
    if not name.lower().endswith((".m4a",) if sound else (".mp4", ".webm", ".mov", ".mkv", ".avi")):
        name += ".m4a" if sound else ".mp4"
    return media.save_upload(name, _clip_bytes(clip), limit=None, export=True)      # our own render: a long one is over the upload limit


def _not_saved(clip: dict, exc: OSError) -> str:
    where = f" It is still in the temp folder as {clip['filename']}." if clip.get("filename") else ""
    return f"The video could not be saved in the media bin ({exc.strerror or exc}).{where}"


def _made_and_kept(make, *args) -> dict:
    """A render or a joined export, kept in the media bin by the job itself: a page that is closed or loaded again while it runs loses nothing."""
    done = make(*args)
    try:
        return {**done, "kept": _keep(done["media"])}
    except OSError as exc:                                         # a full or read-only disk
        raise stitch.RenderError(_not_saved(done["media"], exc)) from exc


def _clip_bytes(clip: dict) -> bytes:
    """The clip's bytes, trimmed when the spec asks for a window. Blocking."""
    src = files.clip_path(clip)
    inn, dur = clip.get("in"), clip.get("dur")
    try:
        needs_trim = (inn is not None and float(inn) > 0.001) or dur is not None
    except (TypeError, ValueError):
        needs_trim = True
    if not needs_trim:
        with open(src, "rb") as fh:
            return fh.read()
    out = files.temp_file(f"funui_import_{int(time.time() * 1000)}.mp4")
    try:
        files.trim(src, out, inn, dur)
        with open(out, "rb") as fh:
            return fh.read()
    finally:
        try:
            os.remove(out)
        except OSError:
            pass


PROVIDES = {"routes": routes}
