"""The client against a real FunUI server (stand-in runner) on a local port."""

import json
import asyncio
import hashlib
import os
import stat
import sys
import threading
import time

import pytest

pytest.importorskip("aiohttp")
pytest.importorskip("torch")

from aiohttp import web  # noqa: E402

from client.connection import Connection, ServerError  # noqa: E402
from client.sync import BOTH, LOCAL, SERVER, MediaSync  # noqa: E402
from client.tunnel import Target, Tunnel, TunnelError, command, free_port  # noqa: E402
from backend.tests.test_api import make  # noqa: E402
from backend.tests.test_jobs import manifest  # noqa: E402


@pytest.fixture
def served(tmp_path):
    server = make(tmp_path / "srv")
    port = free_port()
    ready = threading.Event()
    holder = {}

    def serve():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        runner = web.AppRunner(server.app())
        loop.run_until_complete(runner.setup())
        loop.run_until_complete(web.TCPSite(runner, "127.0.0.1", port).start())
        holder["loop"], holder["runner"] = loop, runner
        ready.set()
        loop.run_forever()
        loop.run_until_complete(runner.cleanup())

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    ready.wait(5)
    server.queue.start()
    yield server, f"http://127.0.0.1:{port}"
    server.queue.stop()
    holder["loop"].call_soon_threadsafe(holder["loop"].stop)
    t.join(5)


def test_an_upload_goes_on_after_a_cut_line(served, tmp_path, monkeypatch):
    conn = Connection(served[1], chunk=50_000)
    monkeypatch.setattr("client.connection.time.sleep", lambda _s: None)
    data, real, cuts = os.urandom(120_000), conn._request, []
    src = tmp_path / "ref.png"
    src.write_bytes(data)

    def cut(method, path, *a, **k):
        answer = real(method, path, *a, **k)
        if method == "PUT" and "offset=50000" in path and len(cuts) < 2:       # the block arrived, its answer did not
            cuts.append(1)
            raise ServerError(0, "cut")
        return answer
    monkeypatch.setattr(conn, "_request", cut)
    sha = conn.upload(src)
    assert conn.has(sha) == (True, 0) and cuts

    def dead(method, *a, **k):
        if method == "PUT":
            raise ServerError(0, "cut")
        return real(method, *a, **k)
    monkeypatch.setattr(conn, "_request", dead)
    src.write_bytes(data[::-1])
    with pytest.raises(ServerError):
        conn.upload(src)


def test_upload_resume_download_and_jobs(served, tmp_path):
    server, url = served
    conn = Connection(url, chunk=50_000)
    data = os.urandom(180_000)
    src = tmp_path / "clip.mp4"
    src.write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    calls = []
    conn.upload(src, progress=lambda d, t: calls.append(d), should_stop=lambda: len(calls) >= 2)
    assert conn.has(sha) == (False, 100_000)                       # stopped part way
    assert conn.upload(src) == sha and conn.has(sha) == (True, 0)  # resumed, not restarted
    out = conn.download(sha, tmp_path / "back.mp4")
    assert out.read_bytes() == data
    job = conn.submit(manifest())["job"]
    end = time.time() + 5
    while conn.job(job["id"])["state"] != "done" and time.time() < end:
        time.sleep(0.02)
    result = conn.job(job["id"])["results"]["picture"][0]
    assert conn.download(result, tmp_path / "r.png").read_bytes().startswith(b"result")
    with pytest.raises(ServerError) as err:
        conn.submit({"nope": 1})
    assert err.value.status == 422


def sent(sync, *shas, seconds=10):
    end = time.time() + seconds
    while time.time() < end and not all(sync.entries[x].where == BOTH for x in shas):
        time.sleep(0.02)
    return all(sync.entries[x].where == BOTH for x in shas)


def test_the_media_line_sends_the_files_and_remembers_what_only_the_server_has(served, tmp_path):
    server, url = served
    folder = tmp_path / "media"
    folder.mkdir()
    big, small = os.urandom(400_000), os.urandom(1000)
    (folder / "big.mov").write_bytes(big)
    (folder / "ref.png").write_bytes(small)
    seen = []
    sync = MediaSync(folder, tmp_path / "state", Connection(url, chunk=20_000), on_change=lambda e: seen.append((e.path.name if e.path else "", e.where, e.sent)))
    sync.scan()
    sync.check_server()
    assert {e["name"]: e["where"] for e in sync.listing()} == {"big.mov": LOCAL, "ref.png": LOCAL}
    sync.start()
    try:
        assert sent(sync, hashlib.sha256(big).hexdigest(), hashlib.sha256(small).hexdigest())
        assert any(name == "big.mov" and where == LOCAL and 0 < done < len(big) for name, where, done in seen), "its progress is told on the way"
    finally:
        sync.stop()
    (folder / "big.mov").unlink()
    sync.scan()
    assert {e["name"] or "gone": e["where"] for e in sync.listing()} == {"ref.png": BOTH, "gone": SERVER}


def test_tunnel_command_and_failures(tmp_path):
    cmd = command(Target("box", user="root", port=2222, server_port=8190), 9000)
    assert cmd[:3] == ["ssh", "-N", "-T"] and "127.0.0.1:9000:127.0.0.1:8190" in cmd and cmd[-1] == "root@box"
    assert "BatchMode=yes" in cmd and "ExitOnForwardFailure=yes" in cmd and "StrictHostKeyChecking=yes" in cmd
    with pytest.raises(TunnelError, match="host key"):
        command(Target("box", extra=["-o", "StrictHostKeyChecking=no"]), 9000)
    fake = tmp_path / "ssh"
    fake.write_text("#!/bin/sh\necho 'Permission denied (publickey).' >&2\nexit 255\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    with pytest.raises(TunnelError, match="Permission denied"):
        Tunnel(Target("box"), ssh=str(fake)).open(wait=5)


def test_tunnel_reopens_after_a_drop(tmp_path):
    """A stand-in ssh that listens on the forwarded port; killing it must bring a new one up."""
    fake = tmp_path / "ssh"
    fake.write_text(f"""#!{sys.executable}
import socket, sys
spec = sys.argv[sys.argv.index("-L") + 1]
port = int(spec.split(":")[1])
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(("127.0.0.1", port)); s.listen()
while True:
    c, _ = s.accept(); c.close()
""")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    t = Tunnel(Target("box"), ssh=str(fake))
    t.open(wait=10)
    try:
        assert t.alive()
        first = t.proc.pid
        t.proc.kill()
        end = time.time() + 15
        while time.time() < end and not (t.proc.pid != first and t.alive()):
            time.sleep(0.1)
        assert t.proc.pid != first and t.alive()
    finally:
        t.close()
    assert not t.alive()


@pytest.mark.parametrize("stderr,reason", [
    ("Host key verification failed.", "unknown_host"),
    ("@ WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED! @", "host_key_changed")])
def test_host_key_problems_are_named_and_never_retried(tmp_path, stderr, reason):
    fake = tmp_path / "ssh"
    fake.write_text(f"#!/bin/sh\necho '{stderr}' >&2\nexit 255\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    with pytest.raises(TunnelError) as err:
        Tunnel(Target("box"), ssh=str(fake)).open(wait=5)
    assert err.value.reason == reason


def test_accept_and_forget_host_keys(tmp_path):
    from client.hostkeys import HostKey, accept, forget
    kh = tmp_path / "known_hosts"
    accept(kh, [HostKey("[box]:2222 ssh-ed25519 AAAA", "ssh-ed25519", "SHA256:x")])
    accept(kh, [HostKey("[box]:2222 ssh-ed25519 AAAA", "ssh-ed25519", "SHA256:x"), HostKey("other ssh-rsa BBBB", "ssh-rsa", "y")])
    assert kh.read_text().count("box") == 1
    assert forget(kh, Target("box", port=2222)) == 1 and kh.read_text() == "other ssh-rsa BBBB\n"


def test_odd_hosts_and_host_key_options_are_refused():
    for host in ("-oProxyCommand=touch /tmp/x", "box; rm", "a b"):
        with pytest.raises(TunnelError):
            command(Target(host), 9000)
    for extra in (["-o", "StrictHostKeyChecking accept-new"], ["-oUserKnownHostsFile=/dev/null"],
                  ["-o", "KnownHostsCommand=/bin/true"], ["-o", '"HostKeyAlias" x']):
        with pytest.raises(TunnelError, match="host key"):
            command(Target("box", extra=extra), 9000)
    assert "-p" not in command(Target("box"), 9000)              # ~/.ssh/config decides the port
    assert command(Target("box"), 9000)[-2:] == ["--", "box"]


def test_a_chatty_ssh_does_not_stall(tmp_path):
    fake = tmp_path / "ssh"
    fake.write_text(f"""#!{sys.executable}
import socket, sys
port = int(sys.argv[sys.argv.index("-L") + 1].split(":")[1])
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(("127.0.0.1", port)); s.listen()
for i in range(20000):
    sys.stderr.write("channel 3: open failed: connect failed: Connection refused\\n")
sys.stderr.flush()
while True:
    c, _ = s.accept(); c.close()
""")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    t = Tunnel(Target("box"), ssh=str(fake))
    t.open(wait=15)
    try:
        time.sleep(1)
        assert t.alive() and len(t.log) == 200
    finally:
        t.close()


def test_one_bad_file_does_not_block_the_others(served, tmp_path):
    server, url = served
    folder = tmp_path / "m"
    folder.mkdir()
    (folder / "a.bin").write_bytes(b"a" * 1000)
    (folder / "b.bin").write_bytes(b"b" * 1000)
    sync = MediaSync(folder, tmp_path / "s", Connection(url))
    sync.scan()
    (folder / "a.bin").unlink()
    sync.start()
    try:
        assert sent(sync, hashlib.sha256(b"b" * 1000).hexdigest())
    finally:
        sync.stop()


def test_a_tunnel_error_page_does_not_stop_sync(tmp_path):
    """A proxy answering with an HTML 502 page: the file waits, the sync goes on."""
    import http.server
    import socketserver

    class H(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(404)
            self.send_header("Upload-Offset", "0")
            self.end_headers()

        def do_PUT(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = b"<html>502 Bad gateway</html>"
            self.send_response(502)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = socketserver.TCPServer(("127.0.0.1", 0), H)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        folder = tmp_path / "m"
        folder.mkdir()
        (folder / "a.bin").write_bytes(b"x" * 10)
        sync = MediaSync(folder, tmp_path / "s", Connection(f"http://127.0.0.1:{srv.server_address[1]}"))
        sync.scan()
        sync.start()
        time.sleep(1.5)
        assert sync._thread.is_alive()
        assert "unreadable answer" in list(sync.entries.values())[0].error
        sync.stop()
    finally:
        srv.shutdown()


def test_empty_asset_downloads(served, tmp_path):
    server, url = served
    conn = Connection(url)
    sha = server.assets.put(b"")
    assert conn.download(sha, tmp_path / "empty.bin").read_bytes() == b""


def test_loopback_ignores_proxy_settings_and_redirects_keep_the_key_home(served, tmp_path, monkeypatch):
    server, url = served
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    assert Connection(url, key="k").health()["backend_version"]
    from client.connection import is_loopback_url
    assert is_loopback_url("http://127.0.0.1:5") and not is_loopback_url("http://example.com")


def test_plain_http_with_a_key_to_another_machine_is_refused():
    from client import launch
    with pytest.raises(RuntimeError, match="plain http"):
        launch.url("http://203.0.113.5:8190/fun/?key=abc", wait=1)


def test_media_bin_skips_hidden_and_links_out(tmp_path):
    folder = tmp_path / "m"
    (folder / ".git").mkdir(parents=True)
    (folder / ".git" / "obj").write_bytes(b"x")
    secret = tmp_path / "secret.txt"
    secret.write_bytes(b"s")
    (folder / "link.txt").symlink_to(secret)
    (folder / "ok.png").write_bytes(b"p")
    sync = MediaSync(folder, tmp_path / "s", Connection("http://127.0.0.1:1"))
    assert [e["name"] for e in (sync.scan() and sync.listing())] == ["ok.png"]


def test_a_server_only_file_copied_back_is_on_both(tmp_path):
    from client.sync import Entry
    folder = tmp_path / "m"
    folder.mkdir()
    sync = MediaSync(folder, tmp_path / "s", Connection("http://127.0.0.1:1"))
    sha = hashlib.sha256(b"r").hexdigest()
    sync.entries[sha] = Entry(None, sha, 1, SERVER)
    (folder / "r.png").write_bytes(b"r")
    sync.scan()
    assert sync.entries[sha].where == BOTH and sync.entries[sha].path.name == "r.png"


def test_the_media_bin_goes_up_when_a_backend_is_connected(served, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from core import config
    from client.web import Backend
    folder = tmp_path / "bin"
    folder.mkdir()
    data = os.urandom(3000)
    (folder / "0123456789ab.png").write_bytes(data)
    (folder / "index.json").write_text(json.dumps([{"id": "0123456789ab", "filename": "0123456789ab.png"}]))      # the bin's own bookkeeping is not media
    monkeypatch.setattr(config, "MEDIA_DIR", folder)
    server, url = served
    backend = Backend(tmp_path / "state", tmp_path / "install")
    first = backend.media_where()                                     # no backend: every file is only on this computer, and the answer is at once
    assert first["connected"] is False and first["files"]["0123456789ab.png"]["where"] == "local" and "index.json" not in first["files"]
    assert backend.media_sync_run() == {"connected": False, "files": {}}
    backend._sync_to(SimpleNamespace(conn=Connection(url, chunk=20_000)))
    try:
        end = time.time() + 20
        while time.time() < end:
            said = backend.media_where()
            if said["files"].get("0123456789ab.png", {}).get("where") == BOTH:
                break
            time.sleep(0.2)
        assert said["connected"] and list(said["files"]) == ["0123456789ab.png"]
        assert said["files"]["0123456789ab.png"]["where"] == BOTH
        assert server.assets.path(hashlib.sha256(data).hexdigest()).exists()
        for entry in backend.sync.entries.values():                      # a failed file is put back in the line by Sync
            entry.where, entry.error = "local", "could not be sent"
        backend.media_sync_run()
        end = time.time() + 20
        while time.time() < end and backend.media_where()["files"]["0123456789ab.png"]["where"] != BOTH:
            time.sleep(0.2)
        assert backend.media_where()["files"]["0123456789ab.png"]["where"] == BOTH and not backend.media_where()["files"]["0123456789ab.png"]["error"]
    finally:
        backend._sync_to(None)


def test_a_backend_on_another_branch_is_moved_to_the_apps_branch_when_the_person_says_so():
    from client import code_sync
    calls, state = [], {"code": {"branch": "stable", "commit": "aaa", "running": "aaa", "dirty": False}}

    class Conn:
        def health(self):
            return {"code": dict(state["code"])}

        def _json(self, method, path, body=None, ok=(), timeout=None):
            calls.append((method, path, body))
            state["code"] = {"branch": body["branch"], "commit": body["commit"], "running": body["commit"], "dirty": False}
            return {"restarting": True}
    say = code_sync.switch(Conn(), "milestone", "bbb", wait=5, poll=0.01)["say"]
    assert calls == [("POST", "/api/update", {"branch": "milestone", "commit": "bbb", "drop_queue": False})]
    assert "moved from stable to milestone" in say
    assert code_sync.switch(Conn(), "milestone", "bbb", wait=1, poll=0.01)["say"] == ""          # already the same: nothing sent
    assert len(calls) == 1
    state["code"] = {"branch": "stable", "commit": "aaa", "running": "aaa", "dirty": False}
    got = code_sync.switch(Conn(), "milestone", "bbb", wait=5, poll=0.01)
    assert got["restarting"] is True and got["blocked"] is False and "restarted" in got["say"]


def test_an_update_tells_the_backend_which_results_are_here_but_never_a_file_of_the_bin(tmp_path):
    from client import code_sync
    from client.web import Backend
    backend = Backend(tmp_path, tmp_path / "i.json", finder=lambda *a, **k: None)
    backend.delivered.add("a" * 64, "b" * 64)
    backend.delivered.add("a" * 64)
    backend.sync = type("S", (), {"listing": lambda self: [{"name": "0123456789ab.mp4", "sha256": "b" * 64}, {"name": "", "sha256": "a" * 64}]})()
    calls = []

    class Conn:
        def health(self):
            return {"code": {"branch": "milestone", "commit": "old", "running": "old", "repo": "/elsewhere"}}

        def _json(self, method, path, body=None, ok=(), timeout=None):
            calls.append((path, body))
            return {"restarting": True}
    backend.session = type("Session", (), {"conn": Conn(), "mode": "ssh"})()
    assert code_sync.follow(backend, "milestone", "new", moved=True, clean=True)["restarting"]
    assert calls[0][0] == "/api/update" and calls[0][1]["done_with"] == ["a" * 64] and calls[0][1]["mode"] == "clean"
    assert code_sync.follow(backend, "milestone", "new", moved=True)["restarting"]
    assert calls[1] == ("/api/update", {"branch": "milestone", "commit": "new", "drop_queue": True}), "Update and keep deletes nothing"
    assert Backend(tmp_path, tmp_path / "i.json", finder=lambda *a, **k: None).delivered.all() == ["a" * 64, "b" * 64], "remembered over a restart"


def test_a_broken_list_of_results_is_an_empty_one_and_it_stays_short(tmp_path, monkeypatch):
    from client import delivered
    (tmp_path / "d.json").write_text('{"no": ')
    monkeypatch.setattr(delivered, "KEEP", 2)
    got = delivered.Delivered(tmp_path / "d.json")
    assert got.all() == []
    got.add("1", "2", "3")
    assert got.all() == ["2", "3"] == delivered.Delivered(tmp_path / "d.json").all()


def test_a_failed_install_on_the_backend_is_said_after_an_update():
    from client import code_sync
    state = {"code": {"branch": "stable", "commit": "a", "running": "a", "repo": "/elsewhere"}}

    class Conn:
        def health(self):
            return {"code": dict(state["code"])}

        def _json(self, method, path, body=None, ok=(), timeout=None):
            state["code"].update(branch="stable", commit="b", running="b")
            return {"restarting": True, "requirements": {"ran": True, "ok": False, "detail": "\nCould not install: newpkg>=2\nmore"}}
    got = code_sync.switch(Conn(), "stable", "b", wait=5, poll=0.01)
    assert "Could not install: newpkg>=2" in got["say"] and "Could not install" in got["needs"]
    state["code"].update(commit="a", running="a")
    backend = type("B", (), {"session": type("S", (), {"conn": Conn(), "mode": "ssh"})(), "done_with": lambda self: []})()
    got = code_sync.follow(backend, "stable", "b", moved=True)
    assert "Could not install: newpkg>=2" in got["say"] and got["needs"]
    assert code_sync._needs({"requirements": {"ran": False, "ok": True}}) == "" == code_sync._needs({})


def test_backend_switch_restarts_an_old_process_when_checkout_already_matches():
    from client import code_sync

    class Conn:
        running = "aaa"

        def health(self):
            return {"code": {"branch": "milestone", "commit": "bbb", "running": self.running}}

        def _json(self, method, path, body, ok):
            assert (method, path, body) == ("POST", "/api/restart", {"mode": "keep", "drop_queue": False})
            self.running = "bbb"
            return {"restarting": True}

    conn = Conn()
    result = code_sync.switch(conn, "milestone", "bbb", wait=1, poll=0)
    assert result["restarting"] and not result["blocked"]
    assert code_sync.switch(conn, "milestone", "bbb", wait=1, poll=0)["say"] == ""


def test_a_backend_with_local_changes_or_a_refusal_is_left_alone_and_says_so():
    from client import code_sync
    from client.connection import ServerError

    class Dirty:
        def health(self):
            return {"code": {"branch": "stable", "commit": "a", "running": "a", "dirty": True}}
    assert "left on its own code" in code_sync.switch(Dirty(), "milestone", "b", wait=1, poll=0.01)["say"]

    class Busy(Dirty):
        def health(self):
            return {"code": {"branch": "stable", "commit": "a", "running": "a", "dirty": False}}

        def _json(self, *a, **k):
            raise ServerError(409, "Jobs are running or waiting on the server.")
    assert "was not moved" in code_sync.switch(Busy(), "milestone", "b", wait=1, poll=0.01)["say"]
    assert code_sync.switch(Busy(), "milestone", "b", wait=1, poll=0.01)["blocked"] is True


def test_the_sync_line_reports_its_progress_and_resumes_on_its_own(tmp_path):
    from client.sync import MediaSync, Entry, LOCAL

    class Conn:
        def has(self, sha):
            return False, 0
    folder = tmp_path / "bin"
    folder.mkdir()
    (folder / "a.png").write_bytes(b"x" * 1000)
    (folder / "b.png").write_bytes(b"y" * 3000)
    sync = MediaSync(folder, tmp_path / "state", Conn())
    sync.scan()
    sync.check_server()
    first = sync.progress()
    assert first["files"] == 2 and first["bytes"] == 4000 and first["total"] == 4000 and first["name"]
    entry = next(iter(sync.entries.values()))
    entry.sent = entry.size // 2
    again = sync.progress()
    assert again["bytes"] < 4000 and again["total"] == 4000
    for e in sync.entries.values():
        e.where = "both"
    assert sync.progress() == {"files": 0, "bytes": 0, "total": 0, "failed": 0, "checking": 0, "name": ""}


def test_the_line_counts_only_files_the_backend_was_asked_about_and_never_finished_work(tmp_path):
    from client.sync import MediaSync
    there = {hashlib.sha256(b"x" * 1000).hexdigest()}

    class Conn:
        def has(self, sha):
            return sha in there, 0
    folder, quiet = tmp_path / "bin", set()
    folder.mkdir()
    (folder / "a.png").write_bytes(b"x" * 1000)
    (folder / "b.png").write_bytes(b"y" * 3000)
    (folder / "export.mp4").write_bytes(b"z" * 5000)
    sync = MediaSync(folder, tmp_path / "state", Conn(), quiet=lambda: quiet)
    sync.scan()                                                     # the export is not on the list of finished work yet, so it joins the line
    before = sync.progress()
    assert (before["files"], before["checking"]) == (0, 3), "nothing is said to need sending before the backend answered"
    quiet.add("export.mp4")
    sync.scan()
    assert len(sync.line) == 2, "finished work leaves the line"
    sync.check_server()
    after = sync.progress()
    assert (after["files"], after["bytes"], after["checking"]) == (1, 3000, 0)


def test_an_answer_older_than_a_finished_upload_does_not_put_the_file_back(tmp_path):
    from client.sync import BOTH, MediaSync
    folder = tmp_path / "bin"
    folder.mkdir()
    (folder / "a.png").write_bytes(b"x" * 1000)

    class Conn:
        def has(self, sha):
            sync.entries[sha].where = BOTH                          # it arrives while this answer is on its way
            return False, 0
    sync = MediaSync(folder, tmp_path / "state", Conn())
    sync.scan()
    sync.check_server()
    assert [e["where"] for e in sync.listing()] == [BOTH] and not sync.line


def test_the_sync_checks_the_server_again_after_it_restarts(tmp_path, monkeypatch):
    import threading
    from client.web import Backend
    from client.sync import MediaSync
    state = {"boot": "a"}
    checks, scans = [], []

    class Conn:
        def health(self):
            return {"boot": state["boot"]}
    sync = MediaSync(tmp_path / "bin", tmp_path / "state", Conn())
    sync.scan = lambda: scans.append(1) or []
    sync.check_server = lambda: checks.append(state["boot"])
    backend = Backend(tmp_path, tmp_path / "i.json", finder=lambda *a, **k: None)
    backend.sync = sync
    waits = []

    def wait(timeout=None):
        waits.append(1)
        if len(waits) == 2:
            state["boot"] = "b"                          # the backend started again between two looks
        if len(waits) >= 4:
            sync._stop.set()
        return sync._stop.is_set()
    sync._stop = types_wait = type("E", (), {"is_set": lambda self: sync_done(), "wait": staticmethod(wait), "set": lambda self: done.append(1)})()
    done = []
    sync_done = lambda: bool(done)
    backend._resume_sync(sync)
    assert checks == ["a", "b"] and len(scans) >= 3


def test_backend_lag_counts_as_an_update():
    """Settings ▸ Updates shows an update when only the backend runs older code (this app's copy is up to date)."""
    from types import SimpleNamespace
    from client import code_sync

    def with_code(code, mode="ssh"):
        conn = SimpleNamespace(health=lambda: {"code": code})
        return SimpleNamespace(session=SimpleNamespace(conn=conn, mode=mode))

    assert code_sync.lag(with_code({"branch": "milestone", "commit": "a", "running": "a"}), "milestone", "b")["behind"]
    assert "stable" in code_sync.lag(with_code({"branch": "stable", "commit": "b"}), "milestone", "b")["say"]
    assert not code_sync.lag(with_code({"branch": "milestone", "commit": "b", "running": "b"}), "milestone", "b")["behind"]
    assert code_sync.lag(with_code({"branch": "milestone", "commit": "b", "running": "a"}), "milestone", "b")["behind"]
    assert not code_sync.lag(SimpleNamespace(session=None), "milestone", "b")["behind"]


def test_a_partial_file_with_a_gap_is_fetched_again_whole_not_refused(served, tmp_path):
    """A kill during a download leaves a part file as long as the result with an empty tail: the next try must recover by itself."""
    server, url = served
    conn = Connection(url, chunk=50_000)
    data = os.urandom(180_000)
    src = tmp_path / "clip.mp4"
    src.write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    conn.upload(src)
    (tmp_path / f".{sha[:16]}.part").write_bytes(data[:60_000] + b"\0" * 120_000)
    assert conn.download(sha, tmp_path / "back.mp4").read_bytes() == data


def test_two_downloads_on_one_connection_take_turns(served, tmp_path):
    import threading
    server, url = served
    conn = Connection(url, chunk=50_000)
    blobs = [os.urandom(120_000), os.urandom(120_000)]
    shas = []
    for i, blob in enumerate(blobs):
        f = tmp_path / f"s{i}.bin"
        f.write_bytes(blob)
        shas.append(conn.upload(f))
    got = {}
    threads = [threading.Thread(target=lambda i=i: got.__setitem__(i, conn.download(shas[i], tmp_path / f"d{i}.bin").read_bytes())) for i in (0, 1)]
    [t.start() for t in threads]
    [t.join(20) for t in threads]
    assert got == {0: blobs[0], 1: blobs[1]}


def test_a_download_piece_survives_a_reset_and_a_wrong_answer_from_the_door_and_hears_stop(monkeypatch):
    import pytest
    from client import connection
    conn = connection.Connection("http://127.0.0.1:1")
    monkeypatch.setattr(connection.time, "sleep", lambda s: None)
    conn.add_lane("http://door:1", key="k")
    seen = []

    def request(method, path, headers=None, timeout=0, base=None, **_):
        seen.append(base)
        if len(seen) == 1:
            return 401, {}, b""                      # the door answers wrongly
        if len(seen) == 2:
            raise ConnectionResetError("reset")      # a reset mid-body
        conn._tl.wait = 0.0
        return 206, {}, b"abc"
    monkeypatch.setattr(conn, "_request", request)
    import threading
    conn._lock, conn._pieces, conn._routes = threading.Lock(), [], set()
    conn._tl.wait = None
    assert conn._piece("s", 0, 2)[2] == b"abc" and seen[0] == "http://door:1" and seen[1:] == [None, None]
    monkeypatch.setattr(conn, "_request", lambda *a, **k: (503, {}, b""))
    with pytest.raises(connection.DownloadStopped):
        conn._piece("s", 0, 2, should_stop=lambda: True)


def test_a_door_that_failed_a_piece_is_left_alone_for_a_while():
    from client.connection import Connection
    conn = Connection("http://127.0.0.1:1", key="k")
    conn.add_lane("http://127.0.0.1:2", key="k", alive=lambda: True)
    assert conn._door() == "http://127.0.0.1:2"
    conn.__dict__.setdefault("_lane_bad", {})["http://127.0.0.1:2"] = time.monotonic()
    assert conn._door() is None and conn._door() is None


def test_a_corrupt_download_is_not_waited_out_like_a_dead_line():
    from client.connection import CorruptDownload
    from client.runs import Runs
    runs = Runs.__new__(Runs)
    runs.lock = threading.RLock()
    runs.jobs = {"j": {}}
    answers = [runs._line_down(CorruptDownload("bad"), "j") for _ in range(4)]
    assert answers == [True, True, False, False]


def test_the_connected_line_never_shows_the_key_in_the_link():
    from client import find
    assert find.describe({"kind": "url", "address": "https://box.example/fun/?key=SECRET"}) == "https://box.example/fun/"


def test_a_quiet_file_does_not_go_up_by_itself(served, tmp_path):
    server, url = served
    folder = tmp_path / "m"
    folder.mkdir()
    (folder / "render.mp4").write_bytes(b"r" * 1000)
    (folder / "ref.png").write_bytes(b"p" * 1000)
    render, ref = (hashlib.sha256(c * 1000).hexdigest() for c in (b"r", b"p"))
    sync = MediaSync(folder, tmp_path / "s", Connection(url), quiet=lambda: {"render.mp4"})
    sync.scan()
    sync.check_server()
    assert sync.line == [ref] and sync.progress()["files"] == 1, "it does not go up by itself and is not counted as on its way"
    assert {e["name"]: e["quiet"] for e in sync.listing()} == {"render.mp4": True, "ref.png": False}
    sync.start()
    try:
        assert sent(sync, ref)
        assert sync.entries[render].where == LOCAL and sync.progress()["files"] == 0
    finally:
        sync.stop()
    (folder / "copy.mp4").write_bytes(b"r" * 1000)            # the same file brought in by the person as well
    sync.scan()
    assert sync.entries[render].quiet is False


def test_the_app_does_not_restart_or_quit_while_its_own_backend_installs(tmp_path, monkeypatch):
    import asyncio
    import os
    from aiohttp.test_utils import TestClient, TestServer
    from client.connection import ServerError
    from client.web import Backend, _started_and_busy, build_app
    from core import update
    state = {"held": "An add-on is installing on the backend."}

    class Conn:
        base = "http://127.0.0.1:1"

        def health(self):
            return dict(state)

        def _json(self, method, path, body=None, ok=(), timeout=None):
            if path == "/api/stop":
                raise ServerError(409, "Not now.")
            return dict(state)
    child = type("Child", (), {"poll": lambda self: None})()
    session = type("Session", (), {"conn": Conn(), "mode": "local", "child": child, "close": lambda self: None})()
    backend = Backend(tmp_path / "state", tmp_path / "none.json", finder=lambda *a, **k: None)
    touched, killed = [], []
    monkeypatch.setattr(update, "pull", lambda *a, **k: touched.append(1) or {})
    monkeypatch.setattr(os, "kill", lambda *a: killed.append(a))
    assert _started_and_busy(session), "nor is it closed when another one is connected"

    async def go():
        backend.session, backend.how = session, "started"
        async with TestClient(TestServer(build_app(backend, tmp_path / "cache"))) as client:
            backend.session, backend.how = session, "started"
            for path, field in (("/fun/api/git/update", "detail"), ("/fun/api/quit", "error")):
                got = await client.post(path, json={})
                assert got.status == 409 and "installing" in (await got.json())[field], path
            for held in (state["held"], ""):
                state["held"], state["refuse"] = held, True
                got = await client.post("/fun/api/backend/stop", json={})
                assert got.status == 409 and (await got.json())["busy"] is (not held), "only jobs can be dropped to stop it"
            assert (await client.post("/fun/api/quit")).status == 200
            backend.session = None
    asyncio.run(go())
    assert not touched


def test_a_commit_shortened_to_another_length_is_the_same_commit():
    from client import code_sync
    from core import update as u
    assert u.same_commit("1a2b3c4d", "1a2b3c4d5e") and u.same_commit("1a2b3c4d5e", "1a2b3c4d") and not u.same_commit("1a2b3c4d", "1a2b3c4e55")
    assert not u.same_commit("", "1a2b3c4d") and not u.same_commit(None, "1a2b3c4d")

    class Conn:
        def health(self):
            return {"code": {"branch": "milestone", "commit": "1a2b3c4d", "running": "1a2b3c4"}}

    class Backend:
        session = type("S", (), {"conn": Conn(), "mode": "ssh"})()

        def done_with(self):
            return []
    assert code_sync.lag(Backend(), "milestone", "1a2b3c4d5e") == {"behind": False, "say": ""}
    assert code_sync.switch(Conn(), "milestone", "1a2b3c4d5e", wait=1, poll=0) == {"say": "", "restarting": False, "blocked": False}
    assert "already runs the same code" in code_sync.follow(Backend(), "milestone", "1a2b3c4d5e", moved=False, force=False)["say"]


def test_a_line_too_slow_for_a_whole_block_sends_smaller_ones(served, tmp_path, monkeypatch):
    conn = Connection(served[1], chunk=8 * 2 ** 20)
    monkeypatch.setattr("client.connection.time.sleep", lambda _s: None)
    data, real, sizes = os.urandom(5 * 2 ** 20), conn._request, []
    (tmp_path / "clip.mp4").write_bytes(data)

    def slow(method, path, body=None, *a, **k):
        if method == "PUT":
            sizes.append(len(body))
            if len(body) > 600_000:
                raise ServerError(0, "not sent in time")
        return real(method, path, body, *a, **k)
    monkeypatch.setattr(conn, "_request", slow)
    sha = conn.upload(tmp_path / "clip.mp4")
    assert conn.has(sha) == (True, 0) and min(sizes) == 512 * 1024
    monkeypatch.setattr(conn, "_request", real)
    (tmp_path / "next.mp4").write_bytes(data[::-1])
    conn.upload(tmp_path / "next.mp4")
    assert conn.block > 512 * 1024, "and larger ones again when the line is quick"


@pytest.mark.parametrize("answer", ["already there", "refused"])
def test_results_go_from_the_backend_when_an_update_restarts_nothing(answer):
    from client import code_sync
    calls = []

    class Conn:
        def health(self):
            return {"code": {"branch": "milestone", "commit": "old", "running": "old", "repo": "/elsewhere"}}

        def _json(self, method, path, body=None, ok=(), timeout=None):
            calls.append((path, body))
            if path == "/api/update" and answer == "refused":
                raise ServerError(409, "local changes")
            return {}
    backend = type("B", (), {"session": type("S", (), {"conn": Conn(), "mode": "ssh"})(), "done_with": lambda self: ["a" * 64]})()
    code_sync.follow(backend, "milestone", "new", moved=True)
    assert [path for path, _body in calls] == ["/api/update"]
    code_sync.follow(backend, "milestone", "new", moved=True, clean=True)
    assert calls[-1] == ("/api/storage/clean", {"done_with": ["a" * 64], "mode": "clean"})


@pytest.mark.parametrize("path,sent,asked,named", [("/fun/api/git/restart", {"mode": "clean"}, "/api/restart", ["a" * 64]), ("/fun/api/git/restart", {"mode": "keep"}, "/api/restart", None),
                                                   ("/fun/api/backend/stop", {}, "/api/stop", ["a" * 64])])
def test_restart_and_clean_and_stop_let_go_of_the_results_here_and_restart_and_keep_does_not(tmp_path, path, sent, asked, named):
    import types
    from aiohttp.test_utils import TestClient, TestServer
    from client import web
    calls = []
    backend = web.Backend(tmp_path / "state", tmp_path / "i.json", finder=lambda *a, **k: types.SimpleNamespace(session=None, how="", tried=[]))
    backend.search = backend.look_here = lambda *a, **k: None
    backend.delivered.add("a" * 64)
    app = web.build_app(backend, tmp_path / "cache")

    def _json(method, path, body=None, **k):
        calls.append((path, body))
        return {}

    async def go():
        async with TestClient(TestServer(app)) as tc:
            backend.session = types.SimpleNamespace(conn=types.SimpleNamespace(_json=_json, health=lambda: {}), mode="ssh", close=lambda: None, child=None)
            await tc.post(path, json=sent)
    asyncio.run(go())
    assert [b.get("done_with") for p, b in calls if p == asked] == [named]


@pytest.mark.parametrize("sent,clean", [({"branch": "x", "mode": "clean"}, True), ({"branch": "x", "mode": "keep"}, False), ({"branch": "x"}, False)])
def test_only_update_and_clean_asks_for_a_clean(monkeypatch, sent, clean):
    import types
    from aiohttp.test_utils import TestClient, TestServer
    from client import code_sync
    got = []
    monkeypatch.setattr(code_sync, "follow", lambda *a, clean=False, **k: got.append(clean) or {"say": ""})
    monkeypatch.setattr(code_sync.u, "serialised", lambda action, **kw: {"ok": True})
    monkeypatch.setattr(code_sync.u, "_current_commit", lambda: "abc")
    monkeypatch.setattr(code_sync.u, "_current_branch", lambda: "x")
    monkeypatch.setattr("core.restart.restart", lambda: None)

    async def go():
        table, app = web.RouteTableDef(), web.Application()
        code_sync.register(table, "/fun", types.SimpleNamespace(held=lambda: "", close=lambda: None), types.SimpleNamespace(queue=lambda: {"running": [], "pending": []}))
        app.add_routes(table)
        async with TestClient(TestServer(app)) as tc:
            assert (await tc.post("/fun/api/git/update", json=sent)).status == 200
    asyncio.run(go())
    assert got == [clean]


def test_a_door_that_stalls_an_upload_is_not_waited_on_again(tmp_path, monkeypatch):
    from client import connection
    conn = connection.Connection("http://127.0.0.1:1", key="k", chunk=4)
    conn.add_lane("http://door:1", key="k")
    (tmp_path / "a").write_bytes(b"12345678")
    monkeypatch.setattr(conn, "has", lambda sha: (False, 0))
    seen, have = [], [0]

    def request(method, path, body=None, headers=None, timeout=0, base=None):
        seen.append(base)
        if base:
            raise connection.ServerError(0, "The server did not answer in time.", lost=True)
        have[0] += len(body)
        return 200, {}, json.dumps({"offset": have[0], "done": have[0] == 8}).encode()

    monkeypatch.setattr(conn, "_request", request)
    conn.upload(tmp_path / "a", "s")
    assert seen == ["http://door:1", None, None]


def test_sync_queues_only_what_the_bin_lists_and_follows_it(tmp_path):
    from client.sync import MediaSync
    folder = tmp_path / "bin"
    folder.mkdir()
    for name in ("a.jpg", "b.jpg", "left_over.jpg"):
        (folder / name).write_bytes(name.encode())
    listed = {"a.jpg", "b.jpg"}
    sync = MediaSync(folder, tmp_path / "state", None, listed=lambda: set(listed))
    queued = lambda: sorted(sync.entries[s].path.name for s in sync.line)      # noqa: E731
    sync.scan()
    assert queued() == ["a.jpg", "b.jpg"]
    listed.remove("b.jpg")                    # taken out of the bin; the file itself may still lie there
    sync.scan()
    assert queued() == ["a.jpg"] and len(sync.entries) == 1
    listed.add("left_over.jpg")
    sync.scan()
    assert queued() == ["a.jpg", "left_over.jpg"]


def test_the_speed_test_sends_random_files_fetches_one_back_and_removes_them(served, tmp_path):
    from client import speed_test
    server, url = served
    conn = Connection(url, chunk=1 << 20)
    said = []
    got = speed_test.measure(conn, said.append)
    assert got["up"] > 0 and got["down"] > 0 and 4 <= got["mb"] <= 64
    assert any(s.startswith("Uploading") for s in said) and any("Downloading" in s for s in said)
    assert conn._json("GET", "/api/storage")["files"] == 0


def test_the_speed_test_says_when_no_backend_is_connected(tmp_path):
    from types import SimpleNamespace
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from client import speed_test

    async def go():
        table = web.RouteTableDef()
        speed_test.register(table, "/fun", SimpleNamespace(session=None), None)
        app = web.Application()
        app.add_routes(table)
        async with TestClient(TestServer(app)) as http:
            assert (await http.post("/fun/api/speed-test")).status == 409
            assert (await (await http.get("/fun/api/speed-test")).json())["state"] == "idle"

    asyncio.run(go())
