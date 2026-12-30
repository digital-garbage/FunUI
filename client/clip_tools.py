"""Upscale and Interpolate on a clip this computer holds: the clip goes to the backend, which does the work, and the new file comes back.

The screens call the paths v5 served (`/api/m/render/upscale...`, `/api/m/interpolate/...`); this answers them here, as jobs of
its own that the page polls, one at a time. The new file lands in this app's temp folder, where the page finds it by name.
"""

import asyncio
import functools
import os
import re
import shutil
import threading
import time
from pathlib import Path

from aiohttp import web

from core import jobs, video_pipe

from . import recipe
from .connection import DownloadStopped, ServerError, file_sha256

SUBFOLDERS = {"upscale": "funui_upscaled", "interpolate": "funui_interpolated"}
RTX_UPSCALE = "NVIDIA RTX Super Resolution"
BUSY_MODELS = [0]            # upscale-model jobs queued or running here (a reloaded page asks)
TOOL_KINDS = {}
ASKED = {}                   # job -> {tool, media, project_id, client}: what a page asked for, until a page has read how it ended
TOOL_JOBS = set()            # every Upscale and Interpolate job queued or running here: Generate stays on "Generating" while one is, also on a reloaded page


class ToolFailed(Exception):
    """Said to the person as it is."""


def _session(backend):
    session = backend.session
    if session is None or session.conn is None:
        raise ToolFailed("No backend is connected: connect one, then try again.")
    return session


HELD: dict = {}                 # backend job -> why it has not begun (another run has the card)


def _followed(conn, remote: str, interrupted) -> dict:
    """Wait for a tool's job on the backend; raises what ended it early."""
    lost = 0
    while True:
        try:
            interrupted()
        except BaseException:
            try:
                conn._json("POST", f"/api/tools/jobs/{remote}/stop", {})
            except ServerError:
                pass
            raise
        time.sleep(1.0)
        try:
            got = conn._json("GET", f"/api/tools/jobs/{remote}")
            lost = 0
        except ServerError as exc:
            if exc.status == 404:
                raise ToolFailed("The backend restarted while it was working.") from None
            lost += 1
            if lost > 30:
                raise ToolFailed("Lost contact with the backend.") from None
            continue
        if got.get("waiting"):
            HELD[remote] = str(got["waiting"])
        else:
            HELD.pop(remote, None)
        if got["state"] == "error":
            raise ToolFailed(got.get("error") or "failed inside the backend")
        if got["state"] == "stopped":
            raise jobs.Stopped()
        if got["state"] == "done":
            return got


def _held(conn, src) -> str:
    """The name the backend holds this result under, "" when it does not. A result is called by what it was when it came; the settings
    written into the file since then change its own checksum, not the picture."""
    stem = Path(src).stem
    return stem if Path(src).suffix == ".mp4" and re.fullmatch(r"[0-9a-f]{64}", stem) and conn.has(stem)[0] else ""


def run_tool(backend, tool, media, model, options, interrupted=lambda: None, on_here=lambda *shas: None) -> dict:
    """Blocking. Send the clip, wait for the backend's job, fetch the result. -> {"media": {filename, subfolder, type}}. `on_here(*shas)`:
    told what the backend holds and this computer has too."""
    conn = _session(backend).conn
    src = video_pipe.comfy_path(media.get("filename"), media.get("subfolder") or "", media.get("type") or "output")
    if not src or not os.path.isfile(src):
        raise ToolFailed(f"{media.get('filename')} is not in the {media.get('type') or 'output'} folder (anymore).")
    interrupted()
    request = {"tool": tool, "name": os.path.basename(src), "model": model or "", "options": options or {}}
    pieces = video_pipe.parts_of(src) if tool == "upscale" else []           # Interpolate needs both pictures at every seam, so it gets the whole clip
    started = None
    if pieces:                                              # a streamed video the backend made: it still holds the pieces, so nothing is sent
        try:
            started = conn._json("POST", "/api/tools/run", {**request, "sha": pieces[0], "shas": pieces})
        except ServerError as exc:
            if exc.status == 0:
                raise ToolFailed(str(exc)) from None        # any other answer: this backend does not hold them all, the whole clip goes
    if started is None:
        try:
            sha = _held(conn, src) or file_sha256(Path(src))
            conn.upload(Path(src), sha, should_stop=lambda: _stopped(interrupted))
            if media.get("type") == "temp":                 # a result that went back up, not a file of the person's
                on_here(sha)
            interrupted()
            started = conn._json("POST", "/api/tools/run", {**request, "sha": sha})
        except ServerError as exc:
            raise ToolFailed(str(exc)) from None
    remote = started["job_id"]
    try:
        got = _followed(conn, remote, interrupted)
    finally:
        HELD.pop(remote, None)
    result = got["result"]
    folder = Path(video_pipe.comfy_dir("temp") or "") / SUBFOLDERS[tool]
    folder.mkdir(parents=True, exist_ok=True)
    name = video_pipe.free_name(str(folder), media["filename"], "x" if tool == "interpolate" else (model or "up"))
    made = result.get("shas") or []
    files = [folder / f".{remote}-{k:05d}.mov" for k in range(len(made))]
    try:
        for one, dest in zip(made or [result["sha"]], files or [folder / name]):
            conn.download(one, dest, should_stop=lambda: _stopped(interrupted))
        if made:
            video_pipe.join_files(files, folder / name, folder)
        on_here(*(made or [result["sha"]]))
    except DownloadStopped:
        raise jobs.Stopped() from None
    except (ServerError, video_pipe.ClipError) as exc:
        raise ToolFailed(f"The result could not be brought to this computer: {exc}") from None
    finally:
        for piece in files:
            piece.unlink(missing_ok=True)
    recipe.carry(src, folder / name, tool, model or "", options)
    video_pipe.inherit_raw(media, name)             # the next shot continues from the picture before this step, not after it
    return {"media": {"filename": name, "subfolder": SUBFOLDERS[tool], "type": "temp"}}


def _stopped(interrupted) -> bool:
    try:
        interrupted()
    except BaseException:
        return True
    return False


def register(table, base: str, backend, on_here=lambda *shas: None, open_pages=set) -> None:
    """`open_pages()`: the ids of the pages that are open now."""
    def bad(detail, status=400):
        return web.json_response({"detail": detail}, status=status)

    async def body_of(req):
        try:
            body = await req.json()
        except Exception:                          # noqa: BLE001
            return {}
        return body if isinstance(body, dict) else {}

    def info():
        session = backend.session
        if session is None or session.conn is None:
            return {}
        try:
            return session.conn._json("GET", "/api/tools")
        except ServerError:
            return {}

    def start(tool, media, model, options, models: bool, body):
        job = jobs.new(stoppable=True)
        for old in [j for j in ASKED if jobs.get(j) is None]:
            del ASKED[old]
        ASKED[job] = {"tool": tool, "media": media, "project_id": str(body.get("project_id") or ""), "client": str(body.get("client") or "")}
        task = asyncio.create_task(jobs.run(job, functools.partial(run_tool, on_here=on_here), backend, tool, media, model, options, error=(ToolFailed, ValueError), stoppable=True, exclusive=True))
        TOOL_JOBS.add(job)
        TOOL_KINDS[job] = tool
        def finished(_task):
            TOOL_JOBS.discard(job)
            TOOL_KINDS.pop(job, None)
        task.add_done_callback(finished)
        if models:
            BUSY_MODELS[0] += 1
            task.add_done_callback(lambda _t: BUSY_MODELS.__setitem__(0, max(0, BUSY_MODELS[0] - 1)))
        return web.json_response({"job_id": job})

    def media_of(body):
        media = body.get("media")
        if not isinstance(media, dict) or not isinstance(media.get("filename"), str) or not media["filename"]:
            return None
        return {"filename": media["filename"], "subfolder": media.get("subfolder") or "", "type": "temp" if media.get("type") == "temp" else "output"}

    @table.get(base + "/api/m/render/upscale_models")
    async def _models(_req):
        got = await asyncio.to_thread(info)
        up = got.get("upscale") or {}
        return web.json_response({"models": up.get("models") or [], "rtx": up.get("rtx"), "rtx_offered": bool(got) and (up.get("rtx") is not None or bool(up.get("rtx_why"))), "why": str(up.get("rtx_why") or "")})

    @table.post(base + "/api/m/render/upscale")
    async def _upscale(req):
        body = await body_of(req)
        media, model = media_of(body), body.get("model")
        if media is None or not isinstance(model, str) or not model:
            return bad("Send {media: {filename, subfolder, type}, model, rtx_options}.")
        options = body.get("rtx_options") or "{}"
        return start("upscale", media, model, options, model != RTX_UPSCALE, body)

    @table.get(base + "/api/m/render/tool_jobs")
    async def _tool_jobs(_req):
        return web.json_response({"running": sorted(TOOL_JOBS), "kinds": sorted({TOOL_KINDS[j] for j in TOOL_JOBS if j in TOOL_KINDS}), "waiting": next(iter(list(HELD.values())), "")})

    @table.post(base + "/api/m/render/tool_jobs/stop")
    async def _stop_tool_jobs(_req):
        return web.json_response({"stopped": [j for j in sorted(TOOL_JOBS) if jobs.stop(j)]})

    @table.post(base + "/api/m/render/tool_jobs/left")
    async def _left(req):
        """A page that has just opened asks for the jobs nobody waits for: {client, tool} -> {"jobs": [{job_id, media, project_id}]}. Its own from
        before a reload, and those whose page was closed. They are this page's from here on, which puts the result on its clip."""
        body, found = await body_of(req), []
        client, here = str(body.get("client") or ""), open_pages()
        for job, one in ASKED.items():
            state = (jobs.get(job) or {}).get("state")
            if not client or one["tool"] != body.get("tool") or not one["project_id"] or state in (None, "stopped") or (one["client"] != client and one["client"] in here):
                continue
            one["client"] = client
            found.append({"job_id": job, "media": one["media"], "project_id": one["project_id"]})
        return web.json_response({"jobs": found})

    @table.post(base + "/api/m/render/tool_jobs/{job}/told")
    async def _told(req):
        """A page has the end of this job."""
        ASKED.pop(req.match_info["job"], None)
        return web.json_response({})

    @table.get(base + "/api/m/render/upscale_busy")
    async def _busy(_req):
        return web.json_response({"busy": BUSY_MODELS[0] > 0})

    async def stop(req):
        return web.json_response({"stopped": jobs.stop(req.match_info["job"])})

    async def job(req):
        got = jobs.get(req.match_info["job"])
        return web.json_response(got) if got else bad("That job is not known (the app restarted?).", 404)

    table.post(base + "/api/m/render/jobs/{job}/stop")(stop)
    table.get(base + "/api/m/render/upscale/{job}")(job)

    @table.get(base + "/api/m/interpolate/frame_generation")
    async def _frames(_req):
        got = await asyncio.to_thread(info)
        fg = got.get("interpolate") or {}
        return web.json_response({"rtx": fg.get("rtx"), "rtx_offered": bool(got) and (fg.get("rtx") is not None or bool(fg.get("rtx_why"))), "why": str(fg.get("rtx_why") or "")})

    @table.post(base + "/api/m/interpolate/run")
    async def _run(req):
        body = await body_of(req)
        media = media_of(body)
        if media is None:
            return bad("Send {media: {filename, subfolder, type}, options}.")
        return start("interpolate", media, "", body.get("options") or {}, False, body)

    table.post(base + "/api/m/interpolate/jobs/{job}/stop")(stop)
    table.get(base + "/api/m/interpolate/jobs/{job}")(job)
