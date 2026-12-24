"""The trainer's calls, under /api/m/training_lora: the same names the Training screens used, so the client passes them through.

start     POST  a frozen request -> {run}            (the dataset's assets are already on the server)
check     POST  the same request before its files are sent -> {ok}, or why it would be refused
info      GET   what this server can train
run       GET   the run now going on, or the last one, from step `since` of the loss curve
run/pause POST  wait at the end of this step         run/stop POST  end at the end of this step
runs      GET   the finished runs                    runs/{run} GET one record, DELETE forget it
runs/{run}/lora GET the finished LoRA (or ?file= a copy kept along the way)
"""

import asyncio
from typing import List
from urllib.parse import quote

from aiohttp import web

from . import lora as L
from .trainer import TrainError, Trainer

BASE = "/api/m/training_lora"


def routes(trainer: Trainer) -> List[tuple]:
    def bad(why, status=400):
        return web.json_response({"why": why, "error": why}, status=status)

    async def info(_req):
        return web.json_response(await asyncio.to_thread(trainer.info))

    async def start(req):
        try:
            body = await req.json()
        except Exception:                                            # noqa: BLE001
            body = None
        try:
            run = await asyncio.to_thread(trainer.start, body)
        except TrainError as exc:
            return bad(str(exc), 409 if "going on" in str(exc) else 400)
        return web.json_response({"run": run})

    async def check(req):
        """Asked before the set is sent: a setting that is refused must not cost the upload first."""
        try:
            await asyncio.to_thread(trainer.check_settings, await req.json())
        except TrainError as exc:
            return bad(str(exc))
        return web.json_response({"ok": True})

    async def run(req):
        try:
            since = int(req.rel_url.query.get("since") or 0)
        except ValueError:
            since = 0
        return web.json_response(trainer.book.snapshot(since))

    async def pause(_req):
        return web.json_response({"paused": trainer.pause()})

    async def stop(_req):
        return web.json_response({"stopped": await asyncio.to_thread(trainer.stop)})

    async def runs(_req):
        return web.json_response({"runs": [{**r, "resumable": L.has_checkpoint(trainer.checkpoints, r["run"])} for r in trainer.book.history()]})

    async def record(req):
        rec = trainer.book.record(req.match_info["run"])
        if not rec:
            return bad("There is no such run.", 404)
        return web.json_response({**rec, "resumable": L.has_checkpoint(trainer.checkpoints, rec.get("run")), "files": trainer.files_of(rec)})

    async def download(req):
        rec = trainer.book.record(req.match_info["run"])
        name = req.query.get("file") or (rec or {}).get("lora") or ""
        if not rec or name not in trainer.files_of(rec):
            return bad("This run has no such saved LoRA file.", 404)
        path = trainer.lora_path(name)
        if path is None:
            return bad(f"{name} is no longer in the loras folder.", 404)
        return web.FileResponse(path, headers={"Content-Type": "application/octet-stream",
                                               "Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}"})

    async def forget(req):
        return web.json_response({"deleted": await asyncio.to_thread(trainer.forget, req.match_info["run"])})

    return [("GET", BASE + "/info", info), ("POST", BASE + "/check", check), ("POST", BASE + "/start", start), ("GET", BASE + "/run", run),
            ("POST", BASE + "/run/pause", pause), ("POST", BASE + "/run/stop", stop), ("GET", BASE + "/runs", runs),
            ("GET", BASE + "/runs/{run}", record), ("GET", BASE + "/runs/{run}/lora", download), ("DELETE", BASE + "/runs/{run}", forget)]
