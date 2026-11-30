"""The Cancel button of a connection that is still opening."""
import asyncio
import threading
import time
import types

from aiohttp.test_utils import TestClient, TestServer

from client import find, web


class Session:
    closed = False
    conn = None
    mode = "ssh"

    def close(self):
        self.closed = True


def make(tmp_path, monkeypatch, reach):
    monkeypatch.setattr(find, "reach", reach)
    backend = web.Backend(tmp_path / "state", tmp_path / "state" / "i.json", finder=lambda *a, **k: types.SimpleNamespace(session=None, how="", tried=[]))
    backend.search = lambda: None
    backend.look_here = lambda: None
    return backend, web.build_app(backend, tmp_path / "cache")


def test_cancel_lets_the_try_go_and_closes_what_opens_late(tmp_path, monkeypatch):
    release, opened = threading.Event(), []

    def slow(remote, known, trust=None):
        release.wait(10)
        s = Session()
        opened.append(s)
        return s
    backend, app = make(tmp_path, monkeypatch, slow)

    async def go():
        async with TestClient(TestServer(app)) as tc:
            first = asyncio.ensure_future(tc.post("/fun/api/backend", json={"kind": "url", "address": "https://x.example/fun/?key=k"}))
            await asyncio.sleep(0.4)
            cancelled = await (await tc.post("/fun/api/backend/connect/cancel", json={})).json()
            r = await asyncio.wait_for(first, 5)
            body = await r.json()
            again = await (await tc.post("/fun/api/backend/connect/cancel", json={})).json()
            return cancelled, r.status, body, again
    cancelled, status, body, again = asyncio.run(go())
    assert cancelled == {"cancelled": True} and status == 409 and body["cancelled"] is True and again == {"cancelled": False}
    assert backend.session is None
    release.set()
    for _ in range(50):
        if opened:
            break
        time.sleep(0.05)
    time.sleep(0.2)
    assert opened and opened[0].closed and backend.session is None      # the late session was shut, never adopted


def test_a_connection_not_cancelled_is_adopted(tmp_path, monkeypatch):
    s = Session()
    s.conn = types.SimpleNamespace(base="http://127.0.0.1:1")
    backend, app = make(tmp_path, monkeypatch, lambda remote, known, trust=None: s)

    async def go():
        async with TestClient(TestServer(app)) as tc:
            r = await tc.post("/fun/api/backend", json={"kind": "url", "address": "https://x.example/fun/?key=k"})
            return r.status, backend.session, s.closed
    status, held, closed = asyncio.run(go())
    assert status == 200 and held is s and not closed
