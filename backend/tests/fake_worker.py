"""A stand-in worker for the control process tests: python fake_worker.py <port> <mode>. Modes: ok, hang (never answers)."""
import asyncio
import os
import sys

from aiohttp import WSMsgType, web

port, mode = int(sys.argv[1]), (sys.argv[2] if len(sys.argv) > 2 else "ok")


async def health(request):
    if mode == "hang":
        await asyncio.sleep(3600)
    return web.json_response({"boot": "b1", "pid": os.getpid(), "origin": request.headers.get("Origin", ""),
                              "fwd": request.headers.get("X-Forwarded-For", ""), "host": request.host})


async def big(request):
    resp = web.StreamResponse(headers={"Content-Length": str(1 << 20)})
    await resp.prepare(request)
    for _ in range(16):
        await resp.write(b"x" * (1 << 16))
    return resp


async def echo(request):
    body = await request.read()
    return web.json_response({"got": len(body), "method": request.method})


async def sock(request):
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    await ws.send_str("hello")
    async for msg in ws:
        if msg.type == WSMsgType.TEXT:
            await ws.send_str("echo " + msg.data)
    return ws


async def restart(request):
    if mode == "hang":
        await asyncio.sleep(3600)
    return web.json_response({"restarting": True}, status=202)


async def update(request):
    """A slow update (git and pip take a while): answers after `slow_update` seconds, then leaves the way a restarting worker does."""
    if mode == "hang":
        await asyncio.sleep(3600)
    await asyncio.sleep(float(os.environ.get("FAKE_UPDATE_SECONDS", "0")))
    asyncio.get_running_loop().call_later(0.3, os._exit, 75)
    return web.json_response({"restarting": True, "moved": True}, status=202)


async def busy(request):
    return web.json_response({"error": "Jobs are running"}, status=409)

app = web.Application()
app.router.add_get("/api/health", health)
app.router.add_get("/api/big", big)
app.router.add_post("/api/echo", echo)
app.router.add_get("/api/events", sock)
app.router.add_post("/api/restart", restart)
app.router.add_post("/api/update", update)
app.router.add_post("/api/stop", busy)
web.run_app(app, host="127.0.0.1", port=port, print=None)
