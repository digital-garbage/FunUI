"""How fast files go to the backend and come back: random files, sent and fetched the way media and results are."""

import asyncio
import os
import tempfile
import threading
import time
from pathlib import Path

PROBE = 2 << 20                  # sent first, to choose a size that takes a while and not for ever
LEAST, MOST = 4 << 20, 64 << 20
AIM = 10.0                       # seconds one direction should take


def measure(conn, doing) -> dict:
    """Send a random file, fetch it again, delete it there. -> {up, down} in MB/s, the size in MB and the route."""
    sent = []
    with tempfile.TemporaryDirectory() as folder:
        def send(size: int) -> tuple:
            path = Path(folder) / f"up-{size}"
            path.write_bytes(os.urandom(size))              # random: nothing on the way can compress it
            began = time.perf_counter()
            sha = conn.upload(path)
            took = time.perf_counter() - began
            sent.append(sha)
            return sha, took

        try:
            doing("Trying the line")
            _sha, took = send(PROBE)
            size = int(min(MOST, max(LEAST, PROBE / max(took, 0.01) * AIM)))
            doing(f"Uploading {size >> 20} MB")
            sha, up = send(size)
            doing(f"Uploaded at {size / up / 1e6:.2f} MB/s. Downloading {size >> 20} MB")
            began = time.perf_counter()
            conn.download(sha, Path(folder) / "down")
            down = time.perf_counter() - began
            routes = (getattr(conn, "last_download", None) or {}).get("routes") or []
        finally:
            if sent:
                try:                                        # refused while the backend works: the files then go at the next clean
                    conn._json("POST", "/api/storage/clean", {"done_with": sent})
                except Exception:  # noqa: BLE001
                    pass
    return {"up": size / up / 1e6, "down": size / down / 1e6, "mb": size >> 20,
            "route": " and ".join(("the direct port " + r) if ":" in r else r for r in routes)}


def register(table, prefix: str, backend, runs) -> None:
    from aiohttp import web
    lock, state = threading.Lock(), {"state": "idle", "doing": "", "say": ""}

    def put(**now) -> None:
        with lock:
            state.update(now)

    def work(conn) -> None:
        try:
            got = measure(conn, lambda text: put(doing=text))
            put(state="done", say=f"Upload {got['up']:.2f} MB/s, download {got['down']:.2f} MB/s ({got['mb']} MB test"
                                  + (f", over {got['route']}" if got["route"] else "") + ").")
        except Exception as exc:  # noqa: BLE001 -- whatever went wrong is what the person is told
            put(state="failed", say=str(exc)[:400])

    @table.get(prefix + "/api/speed-test")
    async def _state(_req):
        with lock:
            return web.json_response(dict(state))

    @table.post(prefix + "/api/speed-test")
    async def _start(_req):
        session = backend.session
        if session is None or session.conn is None:
            return web.json_response({"detail": "No backend is connected."}, status=409)
        if await asyncio.to_thread(runs.working):
            return web.json_response({"detail": "A run is going or its result is still on the way. Test when it has finished."}, status=409)
        with lock:
            if state["state"] != "running":
                state.update(state="running", doing="Starting", say="")
                threading.Thread(target=work, args=(session.conn,), daemon=True, name="funui-speed-test").start()
            return web.json_response(dict(state))
