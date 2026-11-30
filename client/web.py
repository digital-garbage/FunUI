"""The UI on its own: serves the app and everything that lives on this computer, with no torch and no backend.

Projects, media, shortcuts, story and settings stay here. Generation goes to a
backend, found on open without asking (client/find.py); while none is found
the app still opens and works, and says where it looked.

    python -m client ui [--port 8189] [--state ~/.funui-client]
"""

import asyncio
import threading
from pathlib import Path
from typing import Optional

from aiohttp import web

from . import find, launch

P = "/fun"


class Backend:
    """The one backend this UI talks to, or none. Swapped whole, never edited in place."""

    def __init__(self, state: Path, install_file: Path, finder=find.find):
        self.state, self.install_file, self.finder = Path(state).expanduser(), Path(install_file).expanduser(), finder
        self.lock = threading.Lock()
        self.session: Optional[launch.Session] = None
        self.phase = "searching"            # searching, connected, none
        self.how = ""
        self.where = ""
        self.tried = []
        self.memory = find.Memory(self.state)

    def search(self) -> None:
        got = self.finder(self.state, self.install_file, ssh_known_hosts=self.state / "known_hosts")
        with self.lock:
            self._set(got.session, got.how, got.tried)

    def _set(self, session, how, tried) -> None:
        old, self.session = self.session, session
        if old is not None and old is not session:
            old.close()
        self.how, self.tried = how, list(tried)
        self.phase = "connected" if session is not None else "none"
        self.where = session.conn.base if session is not None and session.conn is not None else ""
        if session is not None and session.mode == "local" and self.where.startswith("http://127.0.0.1:"):
            try:
                self.memory.remember_port(int(self.where.rsplit(":", 1)[1]))
            except ValueError:
                pass

    def connect(self, remote: dict, trust=None) -> None:
        session = find.reach(remote, self.state / "known_hosts", trust)
        with self.lock:
            self._set(session, "remote", [f"Connected to {find.describe(remote)}."])
        self.memory.remember_remote(remote)

    def disconnect(self) -> None:
        with self.lock:
            self._set(None, "", ["Disconnected."])
        self.memory.forget_remote()

    def close(self) -> None:
        with self.lock:
            if self.session is not None:
                self.session.close()
            self.session = None

    def public(self) -> dict:
        with self.lock:
            return {"phase": self.phase, "how": self.how, "where": self.where, "tried": self.tried,
                    "mode": self.session.mode if self.session else ""}


def _remote_from(body: dict) -> dict:
    kind = body.get("kind")
    if kind == "ssh":
        host = str(body.get("host") or "").strip()
        if not host:
            raise ValueError("Give the address of the machine to reach over SSH.")
        user, _, bare = host.rpartition("@")
        out = {"kind": "ssh", "host": bare, "user": user or str(body.get("user") or "")}
        for k in ("port", "server_port"):
            if body.get(k):
                out[k] = int(body[k])
        if body.get("identity"):
            out["identity"] = str(body["identity"])
        return out
    if kind == "url":
        address = str(body.get("address") or "").strip()
        if not address:
            raise ValueError("Paste the link the backend printed.")
        return {"kind": "url", "address": address, "key": str(body.get("key") or "")}
    raise ValueError("Pick SSH or a link.")


def build_app(backend: Backend) -> web.Application:
    from core import routes as core_routes
    app = web.Application(client_max_size=1 << 30)
    table = web.RouteTableDef()

    @table.get(P + "/api/backend")
    async def _status(_req):
        return web.json_response(backend.public())

    @table.post(P + "/api/backend")
    async def _connect(req):
        try:
            body = await req.json()
            remote = _remote_from(body)
            await asyncio.get_running_loop().run_in_executor(None, backend.connect, remote, body.get("trust"))
        except find.NewHost as exc:
            return web.json_response({"error": str(exc), "fingerprints": [
                {"kind": k.kind, "fingerprint": k.fingerprint} for k in exc.keys]}, status=409)
        except (ValueError, RuntimeError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(backend.public())

    @table.delete(P + "/api/backend")
    async def _disconnect(_req):
        await asyncio.get_running_loop().run_in_executor(None, backend.disconnect)
        return web.json_response(backend.public())

    @table.post(P + "/api/backend/search")
    async def _search(_req):
        await asyncio.get_running_loop().run_in_executor(None, backend.search)
        return web.json_response(backend.public())

    app.add_routes(table)                   # first, so these win over any v5 route of the same name
    v5 = web.RouteTableDef()
    core_routes.register(v5)
    app.add_routes(v5)

    async def _start(_app):
        asyncio.get_running_loop().run_in_executor(None, backend.search)

    async def _stop(_app):
        backend.close()

    app.on_startup.append(_start)
    app.on_cleanup.append(_stop)
    return app


def serve(port: int, state: Path, install_file: Path, open_browser: bool = True) -> None:
    backend = Backend(state, install_file)
    app = build_app(backend)
    if open_browser:
        import webbrowser

        async def _open(_app):
            asyncio.get_running_loop().call_later(0.5, webbrowser.open, f"http://127.0.0.1:{port}{P}/")
        app.on_startup.append(_open)
    print(f"FunUI is open at http://127.0.0.1:{port}{P}/", flush=True)
    web.run_app(app, host="127.0.0.1", port=port, print=None)
