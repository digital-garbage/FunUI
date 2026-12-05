import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("aiohttp")
pytest.importorskip("torch")

from client import launch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def test_local_mode_starts_and_stops_the_server(tmp_path):
    s = launch.local(tmp_path, extra=["--no-comfy-search", "--device", "cpu"], wait=120)
    try:
        assert s.conn.health()["backend_version"].startswith("6.")
        assert "sd15" in s.conn.capabilities()["families"]
    finally:
        s.close()
    assert s.child.poll() is not None


def test_server_dies_with_a_killed_client(tmp_path):
    """Kill the client hard (no cleanup runs); its server must stop on its own."""
    script = (
        "import sys, time; sys.path.insert(0, %r)\n"
        "from client import launch\n"
        "s = launch.local(%r, extra=['--no-comfy-search', '--device', 'cpu'])\n"
        "print(s.child.pid, flush=True)\n"
        "time.sleep(600)\n") % (str(REPO), str(tmp_path))
    client = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    pid = int(client.stdout.readline())
    os.kill(client.pid, signal.SIGKILL)
    client.wait()
    end = time.time() + 15
    while time.time() < end:
        try:
            os.kill(pid, 0)
            with open(f"/proc/{pid}/stat") as f:
                if f.read().split(")")[-1].split()[0] == "Z":
                    break
        except (ProcessLookupError, FileNotFoundError):
            break
        time.sleep(0.2)
    else:
        os.kill(pid, signal.SIGKILL)
        pytest.fail("the server outlived its client")


def test_url_mode_takes_the_printed_link(tmp_path):
    s = launch.local(tmp_path, extra=["--no-comfy-search", "--device", "cpu", "--always-key"], wait=120)
    try:
        key = (tmp_path / "state" / "key").read_text().strip()
        with pytest.raises(RuntimeError):
            launch.url(s.conn.base + "/fun/?key=wrong", wait=2)
        u = launch.url(s.conn.base + f"/fun/?key={key}", wait=10)
        assert u.conn.health()["busy"] is False
    finally:
        s.close()


def test_local_restart_brings_a_fresh_server(tmp_path):
    s = launch.local(tmp_path, extra=["--no-comfy-search", "--device", "cpu"], wait=120)
    try:
        first = s.conn.health()["boot"]               # the control process stays; the server behind it is the one replaced
        r = s.conn._json("POST", "/api/restart", {"mode": "clean"}, ok=(202,))
        assert r["restarting"] is True
        end = time.time() + 120
        while time.time() < end:
            try:
                if s.conn.health().get("boot") != first:
                    break
            except Exception:
                pass
            time.sleep(0.3)
        assert s.conn.health()["boot"] != first and s.restarts == 0
        assert s.conn.health()["busy"] is False
    finally:
        s.close()


def test_the_tunnel_watcher_gives_up_on_a_dead_machine(monkeypatch):
    from client import tunnel
    t = object.__new__(tunnel.Tunnel)
    import threading
    t._stop, t.proc, calls = threading.Event(), None, []
    t._stop.wait = lambda timeout=None: False            # no real waiting
    monkeypatch.setattr(tunnel.Tunnel, "_spawn", lambda self, wait: calls.append(1) or (_ for _ in ()).throw(tunnel.TunnelError("down")), raising=False)
    t._keep()
    assert len(calls) == tunnel.Tunnel.MAX_TRIES and t.gave_up is True
