"""What a request gets when the code answering it fails: a sentence the page can show, never a bare "500 Internal Server Error"."""

import json
import logging

from aiohttp import web

log = logging.getLogger("funui")
STARTED = web.RequestKey("funui_answer_started", bool) if hasattr(web, "RequestKey") else "funui_answer_started"      # older aiohttp takes plain names


async def mark_started(request, _response) -> None:
    """Once the first bytes are out, the answer can no longer be replaced."""
    request[STARTED] = True


async def _unreadable(request) -> bool:
    """Whether the request's body is what failed: something that should be JSON and is not."""
    if request.content_type != "application/json":
        return False
    try:
        json.loads(await request.read())
    except (ValueError, RecursionError):
        return True
    return False


async def in_words(request, handler, tell=None):
    """`tell(what, exc)`: where the app shows its own messages, when that is not Python's log."""
    try:
        return await handler(request)
    except (web.HTTPException, ConnectionError):
        raise
    except Exception as exc:  # noqa: BLE001  whatever it is, the page gets words and the Log the details
        if request.get(STARTED):
            raise
        if isinstance(exc, ValueError) and await _unreadable(request):
            return web.json_response({"error": "The request could not be read: it is not valid JSON."}, status=400)
        log.exception("%s %s failed", request.method, request.path)
        if tell:
            tell(f"{request.method} {request.path}", exc)
        return web.json_response({"error": f"FunUI could not do this ({type(exc).__name__}: {exc}). The Log has the details."}, status=500)


def middleware(tell=None):
    @web.middleware
    async def answer(request, handler):
        return await in_words(request, handler, tell)
    return answer
