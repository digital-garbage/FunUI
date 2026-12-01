"""Phrase probe's screens (`/api/m/phrase_probe/...`), answered on this computer from the latest result the server returned."""

from aiohttp import web


def _part():
    from engine.modules.phrase_probe import client as part
    return part


def register(table, base: str) -> None:
    base = base + "/api/m/phrase_probe"

    def state(problem=None):
        part = _part()
        latest = part.latest()
        return {"enabled": part.enabled(), "problem": problem, "latest": latest, "peaks": part.peaks(latest)}

    @table.get(base + "/status")
    async def _status(_req):
        return web.json_response(state())

    @table.post(base + "/enabled")
    async def _enabled(req):
        try:
            body = await req.json()
        except Exception:                                   # noqa: BLE001
            body = {}
        _part().set_enabled(isinstance(body, dict) and body.get("enabled") is True)
        return web.json_response(state())

    @table.post(base + "/clear")
    async def _clear(_req):
        _part().clear()
        return web.json_response(state())

    @table.get(base + "/export")
    async def _export(_req):
        res = _part().latest()
        if res is None:
            return web.json_response({"why": "nothing recorded yet"}, status=404)
        return web.json_response(res, headers={"Content-Disposition": 'attachment; filename="phrase_probe.json"'})
