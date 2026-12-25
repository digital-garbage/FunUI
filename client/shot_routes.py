"""Movement infusion's screens (`/api/m/conditioning_shot_camera/...`), answered on this computer from the memory kept here."""

import asyncio

from aiohttp import web


def register(table, base: str) -> None:
    base = base + "/api/m/conditioning_shot_camera"

    from engine.modules.shot_camera import client as part
    from . import taste

    def key_of(req):
        return str(req.rel_url.query.get("key") or "").strip() or taste.DEFAULT

    @table.get(base + "/memory")
    async def _memory(req):
        try:
            with part.memory(key_of(req)) as memory:
                return web.json_response(memory.summary())
        except ValueError as exc:
            return web.json_response({"why": str(exc)}, status=400)

    @table.post(base + "/forget")
    async def _forget(req):
        try:
            body = await req.json()
            with part.memory(key_of(req)) as memory:
                gone = memory.forget(body.get("kind"), body.get("name"))
        except (ValueError, AttributeError, TypeError) as exc:
            return web.json_response({"why": str(exc)}, status=400)
        return web.json_response({"forgotten": gone})

    @table.post(base + "/rating")
    async def _rating(req):
        try:
            body = await req.json()
            from .taste import valid_faults
            faults = body.get("faults")
            if faults is not None and (not valid_faults(faults) or body["rating"] != "disliked" or body.get("axis")):
                raise ValueError("Invalid detailed camera rating")
            await asyncio.to_thread(part.rate, str(body["job"]), body["rating"], body.get("axis"), faults)
        except (KeyError, ValueError, TypeError) as exc:
            return web.json_response({"why": str(exc)}, status=400)
        return web.json_response({"ok": True})
