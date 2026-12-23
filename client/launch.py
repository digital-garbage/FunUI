"""Start or reach a FunUI server in one of the three modes.

* local:  this computer runs the server too. It is started as a child of the
          client and stops when the client stops.
* ssh:    the server runs on another machine; the client opens an SSH tunnel to it.
* url:    the server is reachable at an address (for example a Cloudflare tunnel)
          and opens with its key.
"""

from core import log_policy

import os
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path
from typing import List, Optional

from .connection import Connection, ServerError
from .tunnel import Target, Tunnel, free_port

REPO = Path(__file__).resolve().parents[1]


RESTART_CODE = 75
LEAVE_SECONDS = 50.0         # our own server leaves in a moment, unless it writes a LoRA training down first (it takes up to 40 seconds for that)


class Session:
    """One live connection, whatever the mode. `close()` undoes what opening did.

    In local mode the client owns the server: when the server exits asking for a restart
    ("Restart and clean" / "Restart and keep"), the client starts a fresh one on the same port."""

    def __init__(self, conn: Connection, mode: str, child: Optional[subprocess.Popen] = None,
                 tunnel: Optional[Tunnel] = None, spawn=None):
        self.conn, self.mode, self.child, self.tunnel = conn, mode, child, tunnel
        self.direct_why = ""                      # why files go over SSH, while they do
        self.direct = ""                          # the rental's direct download door, when it forwards one (see `open_direct`)
        self.spawn = spawn
        self.closing = False
        self.restarts = 0
        if child is not None and spawn is not None:
            import threading
            threading.Thread(target=self._keep, daemon=True, name="funui-server-watch").start()

    def _keep(self) -> None:
        while not self.closing:
            code = self.child.wait()
            if self.closing or code != RESTART_CODE:
                return
            self.restarts += 1
            self.child = self.spawn()

    def close(self) -> None:
        self.closing = True
        if self.tunnel is not None:
            self.tunnel.close()
        if self.child is not None and self.child.poll() is None:
            self.child.terminate()
            try:
                self.child.wait(LEAVE_SECONDS)
            except subprocess.TimeoutExpired:
                self.child.kill()


class KeyNeeded(RuntimeError):
    """A FunUI backend is there, and asks for its key (it was started with --always-key)."""


def wait_healthy(conn: Connection, seconds: float, child: Optional[subprocess.Popen] = None,
                 key_file: Optional[Path] = None) -> dict:
    end = time.monotonic() + seconds
    last = ""
    while time.monotonic() < end:
        if key_file is not None and conn.key is None and key_file.is_file():
            conn.key = key_file.read_text().strip() or None      # our own server's key, for --always-key
        if child is not None and child.poll() is not None:
            raise RuntimeError(f"The FunUI server stopped while starting (code {child.returncode}).")
        try:
            return conn.health()
        except (OSError, ServerError) as exc:
            last = str(exc)
            if getattr(exc, "status", 0) == 401 and key_file is None and "needs its key" in last:
                raise KeyNeeded(last) from None
        time.sleep(0.2)
    raise RuntimeError(f"The FunUI server did not answer within {seconds:.0f} seconds ({last}).")


def local(root: Path, port: int = 0, extra: List[str] = (), python: str = sys.executable,
          wait: float = 120.0) -> Session:
    port = port or free_port()
    cmd = [python, "-m", "backend", "--root", str(root), "--host", "127.0.0.1", "--port", str(port),
           "--parent-pid", str(os.getpid()), *extra]
    if log_policy.xverbose:
        cmd.append("--xverbose")
    env = dict(os.environ, PYTHONPATH=str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    folder = Path(root).expanduser()

    def spawn():
        log_path = folder / "server.log" if folder.is_dir() else Path(os.devnull)
        with open(log_path, "ab") as log:                  # the child keeps its own copy of the handle
            return subprocess.Popen(cmd, cwd=str(REPO), env=env, stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT)

    child = spawn()
    conn = Connection(f"http://127.0.0.1:{port}")
    try:
        wait_healthy(conn, wait, child, key_file=folder / "state" / "key")
    except Exception:
        Session(conn, "local", child=child).close()
        raise
    return Session(conn, "local", child=child, spawn=spawn)


def ssh(target: Target, known_hosts: Path, confirm=None, wait: float = 30.0) -> Session:
    """Open the tunnel. A host seen for the first time, or one that shows another key than the one kept, is shown to
    `confirm(keys, changed)` (fingerprints); its keys are kept, in place of the old ones, only when that returns True.
    Without `confirm`, such a host is refused."""
    from .hostkeys import accept, forget, host_name, scan
    from .tunnel import TunnelError
    tunnel = Tunnel(target, known_hosts=str(known_hosts))
    try:
        url = tunnel.open()
    except TunnelError as exc:
        changed = exc.reason == "host_key_changed"
        if not (changed or exc.reason == "unknown_host") or confirm is None:
            raise
        keys = scan(target)
        if not confirm(keys, changed):
            raise TunnelError(f"Not connected: the host key of {target.host} was not accepted.", "declined") from None
        if changed and not forget(Path(known_hosts), target):
            raise TunnelError(f"The old key of {target.host} is in this computer's own SSH list (~/.ssh/known_hosts), which FunUI does not "
                              f"change. Remove it there with: ssh-keygen -R \"{host_name(target)}\"", "host_key_changed") from None
        accept(Path(known_hosts), keys)
        tunnel = Tunnel(target, known_hosts=str(known_hosts))
        url = tunnel.open()
    conn = Connection(url)
    try:
        wait_healthy(conn, wait)
    except KeyNeeded:
        tunnel.close()
        raise RuntimeError(f"The backend on {target.host} asks for its key, because it was started with --always-key. Start it there without "
                           "--always-key to connect over SSH, or start it with --remote and paste the link it prints.") from None
    except Exception:
        tunnel.close()
        raise RuntimeError(f"The tunnel to {target.host} is open, but no FunUI server answers on its port "
                           f"{target.server_port}. Is the server started there?") from None
    session = Session(conn, "ssh", tunnel=tunnel)
    open_direct(session)
    return session


DIRECT_RETRY = 20.0       # seconds between asks for the direct port while it is not open


def open_direct(session: Session) -> None:
    """When the rental forwards the backend's direct download door, results come over it, straight, beside the SSH tunnel (which a
    long route holds to a few Mbit/s); everything else stays on SSH. Checked in the background: a door that does not answer is not used."""
    import threading
    import urllib.request

    import time

    def once() -> str:
        """Takes the door if it answers; otherwise says why not."""
        try:
            got = session.conn._json("GET", "/api/direct", timeout=10)
        except Exception:  # noqa: BLE001 -- an older backend, or none: the usual way
            return "the backend does not offer a direct port yet (it may be an older version, or restarting)"
        address, key = (got or {}).get("address") or "", (got or {}).get("key") or ""
        if not address or not key:
            return (got or {}).get("why") or "the backend has no direct port open"
        certificate = (got or {}).get("certificate") or ""
        if not certificate:
            return "the direct port is not encrypted by this backend, so FunUI does not use it (update the backend)"
        base = f"https://{address}"
        try:
            probe = Connection(session.conn.base)                 # only its opener is used: it trusts the one certificate the backend gave over SSH
            probe.add_lane(base, key=key, certificate=certificate)
            status, _h, _d = probe._request("GET", "/api/direct/ping", base=base, timeout=8)
            if status != 200:
                return f"the direct port {address} answered {status}"
        except Exception as exc:  # noqa: BLE001 -- not reachable from here (a firewall, a wrong forward): the usual way
            return f"the direct port {address} does not answer from this computer ({type(exc).__name__})"
        if not session.closing:
            session.conn.add_lane(base, lambda: not session.closing, key=key, certificate=certificate)
            session.direct = address
        return ""

    def one():
        # Asked again while it is not open: a backend that restarts after an update opens its door only then.
        while not session.closing:
            session.direct_why = once()
            if not session.direct_why:
                return
            time.sleep(DIRECT_RETRY)
    threading.Thread(target=one, daemon=True, name="funui-direct").start()


def url(address: str, key: str = "", wait: float = 30.0, allow_plain_http: bool = False) -> Session:
    from .connection import is_loopback_url
    address, _, query = address.partition("?")      # the link the server printed works as it is
    given = urllib.parse.parse_qs(query)
    key, fingerprint = given.get("key", [key])[0], given.get("cert", [""])[0]
    address = address.rstrip("/")
    if address.endswith("/fun"):
        address = address[: -len("/fun")]
    if key and address.startswith("http://") and not is_loopback_url(address) and not allow_plain_http:
        raise RuntimeError("This address is plain http, so the key would travel readable by anyone on the way. "
                           "Use the https address of the tunnel.")
    conn = None
    end = time.monotonic() + wait
    while True:
        try:
            conn = conn or Connection(address, key or None, fingerprint=fingerprint)
            conn.health()
            break
        except ServerError as exc:
            if exc.status == 401:                # a wrong key does not get better by waiting
                raise RuntimeError("The server answered but refused the key. Use the link it printed.") from None
            if time.monotonic() > end:
                raise RuntimeError(f"The FunUI server did not answer within {wait:.0f} seconds ({exc}).") from None
        except OSError as exc:
            if time.monotonic() > end:
                raise RuntimeError(f"The FunUI server did not answer within {wait:.0f} seconds ({exc}).") from None
        time.sleep(0.3)
    return Session(conn, "url")
