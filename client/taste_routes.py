"""The app's taste routes (`/api/m/taste/...`, the paths v5 served), answered on this computer."""

import asyncio
import os
import tempfile
from pathlib import Path

from aiohttp import web

from . import taste as store


def register(table, base: str) -> None:
    base = base + "/api/m/taste"

    def bad(why, status=400, **extra):
        return web.json_response({"why": why, **extra}, status=status)

    @table.get(base + "/keys")
    async def _keys(_req):
        return web.json_response({"keys": store.keys()})

    @table.get(base + "/keys/{name}/kinds")
    async def _kinds(req):
        try:
            return web.json_response({"kinds": await asyncio.to_thread(store.key_kinds, req.match_info["name"])})
        except ValueError as exc:
            return bad(str(exc))

    @table.delete(base + "/keys/{name}/kinds/{kind}")
    async def _clear_kind(req):
        """Forget one kind of one key: its rated rows and waiting captures. The rest of the key stays."""
        name, kind = req.match_info["name"], req.match_info["kind"]
        if not store._KIND.match(kind):
            return bad(f"{kind!r} is not a kind name")
        try:
            await asyncio.to_thread(store.clear_kind, name, kind)
            return web.json_response({"kinds": await asyncio.to_thread(store.key_kinds, name)})
        except ValueError as exc:
            return bad(str(exc))

    @table.post(base + "/rate")
    async def _rate(req):
        try:
            body = await req.json()
            out = await asyncio.to_thread(store.rate, body.get("prompt_id"), body.get("rating"), body.get("axis"), body.get("faults"), body.get("marks"))
        except (ValueError, AttributeError) as exc:
            return bad(str(exc))
        return web.json_response(out)

    @table.post(base + "/generation")
    async def _generation(req):
        """A Generate is starting: captures still waiting for a rating are forgotten, except the run it just queued."""
        body = await req.json() if req.can_read_body else {}
        keep = body.get("prompt_id") if isinstance(body, dict) and isinstance(body.get("prompt_id"), str) else None
        return web.json_response({"dropped": await asyncio.to_thread(store.new_generation, keep)})

    @table.delete(base + "/keys/{name}")
    async def _delete(req):
        name = req.match_info["name"]
        try:
            folder = store._dir(name)
            removed = len(list(folder.glob("*"))) if folder.is_dir() else 0
            await asyncio.to_thread(store.delete, name)
        except ValueError as exc:
            return bad(str(exc))
        return web.json_response({"keys": store.keys(), "deleted": name, "removed": removed})

    @table.get(base + "/keys/{name}/export")
    async def _export(req):
        """A key as a zip, to carry to another computer."""
        name = req.match_info["name"]
        fd, tmp = tempfile.mkstemp(suffix=".zip")
        os.close(fd)
        try:
            await asyncio.to_thread(store.export_key, name, tmp)
            body = await asyncio.to_thread(Path(tmp).read_bytes)
        except ValueError as exc:
            return bad(str(exc))
        finally:
            os.remove(tmp)
        return web.Response(body=body, content_type="application/zip",
                            headers={"Content-Disposition": f'attachment; filename="{name}.zip"'})

    @table.post(base + "/keys/import")
    async def _import(req):
        """Take an exported key (the zip, as the raw request body) under `?name=`, streamed to a temp file."""
        name = req.query.get("name", "")
        if not store.valid(name):
            return bad(f"{name!r} can't be a key name. {store.KEY_RULE}")
        fd, tmp = tempfile.mkstemp(suffix=".zip")
        size = 0
        try:
            with os.fdopen(fd, "wb") as out:
                async for chunk in req.content.iter_chunked(1 << 20):
                    size += len(chunk)
                    if size > store.MAX_BYTES:
                        return bad("that file is larger than 4 GB", 413)
                    out.write(chunk)
            try:
                count = await asyncio.to_thread(store.import_key, name, tmp, req.query.get("overwrite") == "1")
            except FileExistsError:
                return bad(f'A key named "{name}" already exists.', 409, exists=True, key=name)
            except ValueError as exc:
                return bad(str(exc))
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        return web.json_response({"imported": name, "kinds": count, "keys": store.keys()})
