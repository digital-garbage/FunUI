"""A remote backend that goes silent: it is reached again, and nothing else takes its place unless asked."""

import asyncio
import threading
import time
import types

import pytest

pytest.importorskip("aiohttp")

from aiohttp.test_utils import TestClient, TestServer

from client import find, web
from client.connection import ServerError

REMOTE = {"kind": "ssh", "host": "box", "user": "root"}


class Session:
    def __init__(self, mode="ssh", health=None):
        self.mode, self.closed, self.said = mode, False, health
        self.conn = types.SimpleNamespace(base="http://127.0.0.1:1", health=self.health, _json=lambda *a, **k: {})

    def health(self):
        if isinstance(self.said, Exception):
            raise self.said
        return {"boot": "b"}

    def close(self):
        self.closed = True


GONE = ServerError(0, "The server cannot be reached: refused.")


def until(check, seconds=5):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "RECONNECT_WAIT", 0.02)
    monkeypatch.setattr(web.Backend, "_sync_to", lambda self, session: None)
    monkeypatch.setattr(web.Backend, "_note_lag", lambda self, session: None)
    monkeypatch.setattr(find, "_running", lambda *a, **k: None)
    monkeypatch.setattr(find, "installed_backend", lambda *a, **k: {"python": "p", "root": "r"})
    looked = []

    def finder(*_a, **k):
        looked.append(k["remote_too"])
        return types.SimpleNamespace(session=Session("local"), how="started", tried=["Started the backend installed on this computer."])
    b = web.Backend(tmp_path / "state", tmp_path / "i.json", finder=finder)
    b.memory.remember_remote(REMOTE)
    old = Session(health=GONE)
    b._set(old, "remote", [])
    yield types.SimpleNamespace(b=b, old=old, looked=looked, state=tmp_path)
    b.close()


def reach(monkeypatch, answer):
    calls = []

    def go(remote, known, trust=None):
        calls.append(remote)
        return answer(len(calls))
    monkeypatch.setattr(find, "reach", go)
    return calls


def fails(n):
    raise RuntimeError(f"no answer {n}")


def test_it_is_reached_again_and_nothing_on_this_computer_starts(setup, monkeypatch):
    fresh = Session()
    calls = reach(monkeypatch, lambda n: fresh if n == 3 else fails(n))
    assert setup.b.lose(setup.old) is True
    seen = setup.b.public()
    assert seen["phase"] in ("reconnecting", "connected") and setup.old.closed
    assert until(lambda: setup.b.session is fresh)
    now = setup.b.public()
    assert now["phase"] == "connected" and now["how"] == "remote" and now["lost"] is None and len(calls) == 3 and calls[0] == REMOTE
    assert setup.looked == []


def test_after_ten_tries_it_gives_up_and_can_be_asked_to_try_again(setup, monkeypatch):
    calls = reach(monkeypatch, fails)
    setup.b.lose(setup.old)
    assert until(lambda: setup.b.public()["lost"]["gave_up"])
    seen = setup.b.public()
    assert len(calls) == 10 and seen["lost"] == {"name": "root@box over SSH", "of": 10, "tries": 10, "gave_up": True, "why": "no answer 10", "here": True}
    assert seen["phase"] == "none" and seen["stopped"] is True and seen["last"] == "root@box over SSH" and setup.looked == []
    fresh = Session()
    reach(monkeypatch, lambda n: fresh)
    setup.b.try_again()
    assert until(lambda: setup.b.session is fresh)


def test_cancel_starts_nothing_and_forgets_nothing(setup, monkeypatch):
    opening, go_on, late = threading.Event(), threading.Event(), Session()

    def slow(_n):
        opening.set()
        go_on.wait(5)
        return late
    reach(monkeypatch, slow)
    setup.b.lose(setup.old)
    assert opening.wait(5)
    setup.b.let_go()
    seen = setup.b.public()
    assert seen["lost"] is None and seen["phase"] == "none" and seen["stopped"] is True
    assert seen["remembered"] == seen["last"] == "root@box over SSH"
    go_on.set()
    assert until(lambda: late.closed) and setup.b.session is None and setup.looked == []


def test_switching_to_this_computer_leaves_the_remote_remembered_and_untried(setup, monkeypatch):
    reach(monkeypatch, fails)
    monkeypatch.setattr(web, "RECONNECT_WAIT", 30)
    setup.b.lose(setup.old)
    setup.b.switch_here()
    seen = setup.b.public()
    assert setup.looked == [False] and seen["phase"] == "connected" and seen["mode"] == "local" and seen["lost"] is None and seen["last"] == "root@box over SSH"


def test_another_machine_at_the_address_ends_the_tries_at_once(setup, monkeypatch):
    def other(_n):
        raise find.NewHost("box", [], changed=True)
    calls = reach(monkeypatch, other)
    setup.b.lose(setup.old)
    assert until(lambda: setup.b.public()["lost"]["gave_up"])
    assert len(calls) == 1 and "another key" in setup.b.public()["lost"]["why"]


def test_a_backend_on_this_computer_is_looked_for_as_before(setup):
    here = Session("local")
    setup.b._set(here, "running", [])
    assert setup.b.lose(here) is False
    assert setup.b.public()["lost"] is None and setup.b.phase == "none"


def test_the_page_loses_it_after_three_silent_checks_and_drives_the_rest(setup, monkeypatch):
    reach(monkeypatch, fails)
    monkeypatch.setattr(web, "RECONNECT_WAIT", 30)
    app = web.build_app(setup.b, setup.state / "cache")
    app.on_startup.clear()

    async def go():
        async with TestClient(TestServer(app)) as tc:
            setup.old.said = ServerError(503, "The server is starting or restarting. Try again in a moment.")
            for _ in range(5):
                assert (await (await tc.get("/fun/api/backend")).json())["phase"] == "connected", "restarting is not gone"
            setup.old.said = GONE
            phases = [(await (await tc.get("/fun/api/backend")).json())["phase"] for _ in range(3)]
            assert phases == ["connected", "connected", "reconnecting"]
            assert (await tc.post("/fun/api/backend/lost", json={"do": "dance"})).status == 400
            assert (await tc.post("/fun/api/backend/lost", json=[1])).status == 400
            done = await (await tc.post("/fun/api/backend/lost", json={"do": "cancel"})).json()
            assert done["phase"] == "none" and done["lost"] is None
    asyncio.run(go())
    assert setup.looked == []


def test_a_backend_here_that_closed_its_port_is_gone_at_once_and_a_restarting_one_is_not(tmp_path):
    gone = ServerError(0, "The server cannot be reached: refused.")
    gone.refused = True
    child = lambda code: types.SimpleNamespace(poll=lambda: code)  # noqa: E731
    for exc, own, cut in ((gone, None, True), (gone, child(-9), True), (gone, child(None), False), (gone, child(75), False), (GONE, None, False)):
        session = Session("local")
        session.child = own
        assert web._is_cut(session, exc) is cut, (exc, own)
    assert web._is_cut(Session("ssh"), GONE)


def test_a_closed_port_is_told_from_a_slow_answer():
    import socket
    from client.connection import Connection
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with pytest.raises(ServerError) as got:
        Connection(f"http://127.0.0.1:{port}")._json("GET", "/api/health", timeout=2)
    assert got.value.refused is True


def test_the_reason_of_a_failed_try_is_said_in_plain_words():
    said = web._plain_failure(RuntimeError("The server cannot be reached: [Errno 111] Connection refused."))
    assert "Errno" not in said and said.startswith("Nothing answers")
