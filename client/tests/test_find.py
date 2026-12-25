"""Finding a backend on open: running here, installed here, last remote, then nothing. Torch-free."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from client import find, launch
from client.tunnel import free_port


def _serve(body):
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.fixture
def nothing_installed(monkeypatch):
    monkeypatch.setattr(find, "installed_backend", lambda *a, **k: None)


def test_running_backend_is_found_first(tmp_path, nothing_installed):
    srv = _serve({"backend_version": "6.0.0"})
    try:
        got = find.find(tmp_path, tmp_path / "install.json", default_port=srv.server_address[1])
    finally:
        srv.shutdown()
    assert got.how == "running" and got.session.conn.base.endswith(str(srv.server_address[1]))


def test_remembered_port_is_tried_and_a_stranger_is_ignored(tmp_path, nothing_installed):
    stranger = _serve({"hello": "not funui"})
    ours = _serve({"backend_version": "6.0.0"})
    find.Memory(tmp_path).remember_port(ours.server_address[1])
    try:
        got = find.find(tmp_path, tmp_path / "install.json", default_port=stranger.server_address[1])
    finally:
        stranger.shutdown(), ours.shutdown()
    assert got.how == "running" and got.session.conn.base.endswith(str(ours.server_address[1]))


def test_installed_backend_is_started(tmp_path, monkeypatch):
    monkeypatch.setattr(find, "installed_backend", lambda *a, **k: {"python": "py", "root": str(tmp_path)})
    started = {}

    def fake_local(root, python, wait):
        started["python"] = python
        return launch.Session(None, "local")

    monkeypatch.setattr(launch, "local", fake_local)
    got = find.find(tmp_path, tmp_path / "install.json", default_port=free_port())
    assert got.how == "started" and started["python"] == "py"


def test_last_remote_is_reconnected_then_nothing(tmp_path, nothing_installed):
    mem = find.Memory(tmp_path)
    mem.remember_remote({"kind": "ssh", "host": "box", "user": "root", "port": 2222})
    got = find.find(tmp_path, tmp_path / "install.json", default_port=free_port(),
                    reach_remote=lambda r: launch.Session(None, "ssh"))
    assert got.how == "remote" and "root@box port 2222 over SSH" in got.tried[-1]

    def down(_r):
        raise RuntimeError("connection refused")

    got = find.find(tmp_path, tmp_path / "install.json", default_port=free_port(), reach_remote=down)
    assert got.session is None and got.how == ""
    assert [line.split(":")[0] for line in got.tried] == [
        "No backend is running on this computer.", "No backend is installed on this computer.",
        "The last remote backend (root@box port 2222 over SSH) did not answer"]


def test_install_file_names_the_backend_python(tmp_path):
    py = tmp_path / "python"
    py.write_text("")
    (tmp_path / "install.json").write_text(json.dumps({"backend_python": str(py), "root": "~/data"}))
    assert find.installed_backend(tmp_path / "install.json") == {"python": str(py), "root": "~/data"}


def test_memory_file_is_private(tmp_path):
    find.Memory(tmp_path).remember_remote({"kind": "url", "address": "https://x", "key": "k"})
    assert (Path(tmp_path) / "backend.json").stat().st_mode & 0o077 == 0


def test_reconnect_to_a_remote_does_not_list_the_local_misses(tmp_path, nothing_installed):
    find.Memory(tmp_path).remember_remote({"kind": "ssh", "user": "root", "host": "box", "port": 2222})
    got = find.find(tmp_path, tmp_path / "install.json", default_port=free_port(), reach_remote=lambda r: launch.Session(None, "ssh"))
    assert got.how == "remote"
    assert got.tried == ["Reconnected to root@box port 2222 over SSH."]


def test_disconnect_keeps_the_last_remote_for_reconnect_and_forget_erases_it(tmp_path):
    from client import find
    m = find.Memory(tmp_path)
    m.remember_remote({"kind": "ssh", "host": "h", "user": "root", "port": 22})
    m.forget_remote()                                       # a Disconnect
    assert "remote" not in m.get() and m.get()["last_remote"]["host"] == "h"
    m.forget_last()
    assert "last_remote" not in m.get()


def test_a_backend_that_is_still_starting_is_waited_for_and_no_second_one_is_started(tmp_path, monkeypatch):
    calls = []

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            calls.append(1)
            ready = len(calls) > 6
            data = json.dumps({"backend_version": "6.0.0"} if ready else {"error": "The server is starting or restarting. Try again in a moment."}).encode()
            self.send_response(200 if ready else 503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(find, "installed_backend", lambda *a, **k: {"python": "python", "root": str(tmp_path)})
    monkeypatch.setattr(find.launch, "local", lambda *a, **k: pytest.fail("a second backend was about to start"))
    try:
        got = find.find(tmp_path, tmp_path / "install.json", default_port=srv.server_address[1], quick=0.3, start_wait=10)
    finally:
        srv.shutdown()
    assert got.how == "running"


def test_a_backend_that_asks_for_its_key_is_said_and_no_second_one_is_started(tmp_path, monkeypatch):
    class H(BaseHTTPRequestHandler):
        says = "This server needs its key. Open the link the server printed."

        def do_GET(self):
            data = json.dumps({"error": self.says}).encode()
            self.send_response(401)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    started = []
    monkeypatch.setattr(find, "installed_backend", lambda *a, **k: {"python": "py", "root": str(tmp_path)})
    monkeypatch.setattr(launch, "local", lambda *a, **k: started.append(1) or launch.Session(None, "local"))
    try:
        got = find.find(tmp_path, tmp_path / "install.json", default_port=srv.server_address[1])
        assert got.session is None and not started and "asks for its key" in got.tried[0]
        H.says = "Log in first."                       # another program on that port
        assert find.find(tmp_path, tmp_path / "install.json", default_port=srv.server_address[1]).session is not None and started
    finally:
        srv.shutdown()


def test_a_backend_started_by_hand_on_its_own_port_is_found_by_what_it_noted(tmp_path, monkeypatch):
    srv = _serve({"backend_version": "6.0.0"})
    root = tmp_path / "FunUI"
    (root / "state").mkdir(parents=True)
    (root / "state" / "backend.note").write_text(str(srv.server_address[1]))
    (tmp_path / "install.json").write_text(json.dumps({"backend_python": sys.executable, "root": str(root)}))
    monkeypatch.setattr(find.launch, "local", lambda *a, **k: pytest.fail("a second backend was about to start"))
    try:
        got = find.find(tmp_path, tmp_path / "install.json", default_port=1, quick=0.5)
    finally:
        srv.shutdown()
    assert got.how == "running"
