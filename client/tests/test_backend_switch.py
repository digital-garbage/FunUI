"""Changing the connection while a run is on: what this app started stays, and a run is found again where it is."""
import types

import pytest

from client import find, runs as runs_mod, web
from client.connection import ServerError


class Child:
    def __init__(self):
        self.code = None

    def poll(self):
        return self.code


class Session:
    def __init__(self, base, child=None, busy=0, jobs=None):
        self.closed, self.mode, self.child = False, "local" if child else "ssh", child
        self.jobs = jobs or {}
        self.conn = types.SimpleNamespace(base=base, job=self.job, _json=lambda *a, **k: {"busy": {"running": busy, "waiting": 0}})

    def job(self, jid):
        if jid not in self.jobs:
            raise ServerError(404, "no such job")
        return dict(self.jobs[jid])

    def close(self):
        self.closed = True


def backend_of(tmp_path, monkeypatch, found=None):
    monkeypatch.setattr(web.Backend, "_sync_to", lambda self, session: None)
    return web.Backend(tmp_path, tmp_path / "i.json",
                       finder=lambda *a, **k: types.SimpleNamespace(session=found, how="running", tried=["Found."]))


def test_looking_again_keeps_the_backend_this_app_started(tmp_path, monkeypatch):
    own = Session("http://127.0.0.1:9001", Child(), busy=1)
    b = backend_of(tmp_path, monkeypatch, found=Session("http://127.0.0.1:9001", Child()))
    b._set(own, "started", [])
    b.search()
    assert b.session is own and not own.closed and b.phase == "connected"


@pytest.mark.parametrize("busy", [0, 1])
def test_a_started_backend_with_a_run_is_left_to_finish(tmp_path, monkeypatch, busy):
    own, remote = Session("http://127.0.0.1:9001", Child(), busy=busy), Session("http://127.0.0.1:40000")
    b = backend_of(tmp_path, monkeypatch)
    b._set(own, "started", [])
    b._set(remote, "remote", ["Connected."])
    assert own.closed == (not busy) and b.session is remote
    assert any("left to finish" in t for t in b.tried) == bool(busy)
    if busy:
        b.search()
        assert b.session is own and remote.closed and not b.kept
        b._set(None, "", [])
        assert b.kept == [own]
    b.close()
    assert own.closed


def test_a_run_is_found_again_on_the_backend_that_has_it(tmp_path, monkeypatch):
    monkeypatch.setattr(runs_mod, "POLL", 60)
    first = Session("a", jobs={"j": {"id": "j", "state": "running"}})
    now, events = [first], []
    r = runs_mod.Runs(tmp_path, lambda: now[0], events.append)
    try:
        r.jobs["j"] = {"client": "c", "extra": {}, "seen": {"id": "j", "state": "running"}, "outputs": None}
        now[0] = Session("b")
        r._beat()
        assert r.get("j")["state"] == "failed" and "another backend" in r.get("j")["error"]["message"]
        r._beat()
        now[0] = first
        r._beat()
        assert r.get("j")["state"] == "running" and [e["data"]["state"] for e in events] == ["failed", "running"]
    finally:
        r.close()


def test_a_connection_that_can_not_be_remembered_still_works(tmp_path, monkeypatch):
    def full(*_):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(find, "_write", full)
    find.Memory(tmp_path).remember_remote({"kind": "url", "address": "https://x"})
