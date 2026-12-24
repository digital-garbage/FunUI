"""Reference sheet: pictures from the media bin in a labelled grid on white, saved back to the bin as a picture.

Answered on this computer (the bin lives here). Ported from v5; pure Pillow.
"""

import asyncio

from aiohttp import web

from core import media
from . import sheet


def _open(media_id, size=None):
    """A bin picture as a PIL image, or None when it is gone or is not a picture. With `size` it is cut to that slot at once."""
    from PIL import Image
    path = media.path_for(media_id) if isinstance(media_id, str) else None
    item = media.get(media_id) if path else None
    if not item or item.get("kind") != "image":
        return None
    try:
        with Image.open(path) as im:
            im.load()
            return sheet.cover(im, size) if size else im.copy()
    except Exception:                       # noqa: BLE001 -- a file Pillow cannot read is an empty slot, said in "missing"
        return None


def build(body):
    """-> (bin entry, [labels of slots whose picture could not be read], [characters no font here has]). Raises ValueError naming what to fix."""
    if not isinstance(body, dict):
        raise ValueError("Send {rows, cols, format, width, title, slots: [{picture, label}]}.")
    slots = body.get("slots") or []
    _, _, size = sheet.check(body.get("rows", 2), body.get("cols", 3), body.get("format", "1:1"), body.get("width", 512), slots)
    seen: dict = {}

    def opened(media_id):                   # each picture is decoded once, whether it is checked or drawn, and kept at the size of its slot: 36 large photos would fill the memory
        key = media_id if isinstance(media_id, str) else None
        if key not in seen:
            seen[key] = _open(media_id, size)
        return seen[key]
    missing = [str(s.get("label") or i + 1) for i, s in enumerate(slots) if isinstance(s, dict) and s.get("picture") and opened(s["picture"]) is None]
    unread: set = set()
    png = sheet.make(body.get("rows", 2), body.get("cols", 3), body.get("format", "1:1"), body.get("width", 512), body.get("title"), slots, opened, unread)
    name = " ".join(str(body.get("title") or "").replace("/", "-").replace("\\", "-").split())[:60] or "Reference sheet"
    return media.save_upload(f"{name}.png", png, limit=None), missing, sorted(unread)


def register(table, base: str) -> None:
    base = base + "/api/m/refsheet"

    @table.post(base + "/make")
    async def _make(req):
        try:
            body = await req.json()
        except Exception:                   # noqa: BLE001
            body = None
        try:
            entry, missing, unread = await asyncio.to_thread(build, body)
        except ValueError as exc:
            return web.json_response({"detail": str(exc)}, status=400)
        return web.json_response({"media": entry, "missing": missing, "unread": unread})

    @table.get(base + "/formats")
    async def _formats(_req):
        return web.json_response({"formats": list(sheet.FORMATS), "max_slots": sheet.MAX_SLOTS})
