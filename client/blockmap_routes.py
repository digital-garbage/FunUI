"""Block map's screens (`/api/m/block_map/...`), answered on this computer from the maps kept here."""

from aiohttp import web


def register(table, base: str) -> None:
    base = base + "/api/m/block_map"

    def part():
        from engine.modules.block_map import client
        return client

    def view():
        p = part()
        return {"enabled": p.enabled(), "problem": p.problem(), "maps": [f"{n}_blocks.json" for n in sorted(p.maps(), key=int)]}

    @table.get(base + "/status")
    async def _status(_req):
        return web.json_response(view())

    @table.post(base + "/enabled")
    async def _enabled(req):
        try:
            body = await req.json()
        except Exception:                                 # noqa: BLE001
            body = {}
        part().set_enabled(isinstance(body, dict) and body.get("enabled") is True)
        return web.json_response(view())

    @table.post(base + "/clear")
    async def _clear(_req):
        part().clear()
        return web.json_response(view())

    @table.get(base + "/export/{blocks}")
    async def _export(req):
        try:
            data = part().load(int(req.match_info["blocks"]))
        except ValueError:
            data = None
        if data is None:
            return web.json_response({"why": "no map for that block count"}, status=404)
        return web.json_response(data, headers={"Content-Disposition": 'attachment; filename="block_map.json"'})
