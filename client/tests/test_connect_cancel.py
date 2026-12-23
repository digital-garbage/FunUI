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


def test_forgetting_the_last_remote_stops_it_being_tried_again(tmp_path):
    from client import find
    from client.web import Backend
    backend = Backend(tmp_path, tmp_path / "install.json", finder=lambda *a, **k: None)
    backend.memory.remember_remote({"kind": "ssh", "host": "box", "user": "root"})
    assert backend.public()["remembered"] == "root@box over SSH"
    backend.forget()
    assert backend.public()["remembered"] == "" and backend.stopped is True
    assert "remote" not in find.Memory(tmp_path).get()


def test_restart_passes_the_chosen_mode_to_the_backend(tmp_path, monkeypatch):
    """The Restart dialog's "clean" and "keep" reach the backend as asked; anything else is "keep"."""
    backend, app = make(tmp_path, monkeypatch, lambda *a, **k: None)
    sent = []

    class Conn:
        def _json(self, method, path, body, ok=()):
            sent.append((path, body))
            return {"restarting": True}

    session = Session()
    session.conn = Conn()
    backend.session = session

    async def go():
        async with TestClient(TestServer(app)) as tc:
            for body in ({"mode": "clean"}, {"mode": "keep"}, {"mode": "rm -rf"}, {}):
                await tc.post("/fun/api/git/restart", json=body)
    asyncio.run(go())
    assert [b["mode"] for _p, b in sent] == ["clean", "keep", "keep", "keep"]


def test_health_proxy_carries_addon_restart_state(tmp_path, monkeypatch):
    backend, app = make(tmp_path, monkeypatch, lambda *a, **k: None)

    class Conn:
        def health(self):
            return {"boot": "backend-1", "maintenance": {"phase": "idle"}, "addon_restart": True}

    session = Session()
    session.conn = Conn()
    backend.session = session

    async def go():
        async with TestClient(TestServer(app)) as tc:
            response = await tc.get("/fun/api/health")
            return await response.json()

    assert asyncio.run(go())["addon_restart"] is True


def test_a_backend_that_does_not_answer_can_be_forced_like_a_busy_one(tmp_path, monkeypatch):
    backend, app = make(tmp_path, monkeypatch, lambda *a, **k: None)

    class Conn:
        def _json(self, method, path, body, ok=()):
            raise RuntimeError("The server did not answer in time. Try again and agree to stop what it is doing to force it.")

    session = Session()
    session.conn = Conn()
    backend.session = session
    got = {}

    async def go():
        async with TestClient(TestServer(app)) as tc:
            r = await tc.post("/fun/api/git/restart", json={})
            got["status"], got["body"] = r.status, await r.json()
    asyncio.run(go())
    assert got["status"] == 409 and got["body"]["busy"] is True


def test_disconnecting_from_a_backend_on_this_computer_stays(tmp_path, monkeypatch):
    backend, _app = make(tmp_path, monkeypatch, None)
    for mode, stays in (("local", True), ("ssh", False)):
        s = Session()
        s.mode, backend.stopped = mode, False
        backend.session = s
        backend.disconnect()
        assert backend.session is None and backend.stopped is stays


def test_the_page_gets_its_module_names_without_a_backend_that_hangs_and_health_names_the_address(tmp_path, monkeypatch):
    backend, app = make(tmp_path, monkeypatch, lambda *a, **k: None)
    asked = []

    class Conn:
        def capabilities(self, timeout=None):
            asked.append(timeout)
            raise OSError("no answer")

        def health(self):
            return {"boot": "b1"}

    session = Session()
    session.conn = Conn()

    async def go():
        async with TestClient(TestServer(app)) as tc:
            async def get(path):
                return await (await tc.get("/fun/api/" + path)).json()
            alone, none = (await get("modules?names=1"))["modules"], await get("health")
            backend.session, backend.where = session, "http://127.0.0.1:5"
            names = (await get("modules?names=1"))["modules"]
            assert asked == [] and names == alone and "render" in names
            assert (none["where"], (await get("health"))["where"]) == ("", "http://127.0.0.1:5")
            assert [m["id"] for m in (await get("modules"))["modules"]] == names
    asyncio.run(go())


def test_the_apps_own_log_is_given_without_a_backend(tmp_path, monkeypatch):
    from core import log
    _, app = make(tmp_path, monkeypatch, None)

    async def go():
        async with TestClient(TestServer(app)) as tc:
            log.alert("projects", "x.json could not be read (line 1).\nA copy was kept.")
            own = await (await tc.get("/fun/api/log?of=app")).json()
            assert own["lines"][-2].endswith("[Log] Alert: projects | x.json could not be read (line 1).") and own["lines"][-1] == "A copy was kept."
            assert own["tones"][-2:] == ["warn", "warn"] and len(own["tones"]) == len(own["lines"])
            theirs = await (await tc.get("/fun/api/log")).json()
            assert theirs["no_backend"] is True and theirs["lines"] == []
    asyncio.run(go())
