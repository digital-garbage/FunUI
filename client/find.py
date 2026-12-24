"""Finding a backend when the UI opens, without asking first.

In order:
1. a backend already running on this machine (the usual port, then the ports the
   UI last saw one on);
2. a backend installed on this machine but stopped: started, and stopped again
   when the UI closes;
3. the last remote backend this UI used (SSH or a link), reconnected;
4. nothing found: the UI opens anyway and asks where the backend is.

Each step that does not find one says why in one plain line, so "nothing found"
can always explain itself.
"""

import importlib.util
import json
import logging
import os
import shutil
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

from shared import alone

from . import launch
from .connection import Connection, ServerError

DEFAULT_PORT = 8190


@dataclass
class Found:
    session: Optional["launch.Session"] = None
    how: str = ""                                   # "running", "started", "remote" or ""
    tried: List[str] = field(default_factory=list)


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = os.open(tmp, flags, 0o600)              # may hold a link's key: this user only, from the first byte
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(data, indent=1))
    if os.name != "nt":
        os.chmod(tmp, 0o600)                     # a leftover temp file from before keeps its old mode otherwise
    os.replace(tmp, path)


class Memory:
    """What the UI remembers between starts, in its own folder: the last remote and the local ports seen."""

    LOCK = threading.Lock()                     # connecting and looking around both write it, each on its own thread

    def __init__(self, folder: Path):
        self.path = Path(folder).expanduser() / "backend.json"

    def get(self) -> dict:
        return _read(self.path)

    def _change(self, edit: Callable[[dict], None]) -> None:
        """A full disk or a locked folder costs the memory of this connection, never the connection."""
        with self.LOCK:
            data = self.get()
            edit(data)
            try:
                _write(self.path, data)
            except OSError as exc:
                logging.getLogger(__name__).warning("The connection could not be remembered for the next start: %s", exc)

    def remember_remote(self, remote: dict) -> None:
        self._change(lambda data: data.update(remote=remote, last_remote=remote))       # last_remote stays after a Disconnect, so Reconnect has something to use

    def forget_remote(self) -> None:
        """Not tried again at the next start (the last one stays for Reconnect)."""
        self._change(lambda data: data.pop("remote", None))

    def forget_last(self) -> None:
        self._change(lambda data: (data.pop("remote", None), data.pop("last_remote", None)))

    def remember_port(self, port: int) -> None:
        self._change(lambda data: data.update(ports=([port] + [p for p in data.get("ports", []) if p != port])[:4]))


def installed_backend(install_file: Path, python: str = sys.executable) -> Optional[dict]:
    """How to start the backend on this machine, or None when it is not installed here.

    The install scripts write `install.json` with the python that has the backend's
    packages. Without one (a source checkout), this same python counts when it can
    import torch."""
    data = _read(install_file)
    if data.get("backend_python") and Path(data["backend_python"]).exists():
        return {"python": data["backend_python"], "root": data.get("root", str(Path(__file__).resolve().parent.parent))}
    if importlib.util.find_spec("torch") is not None and importlib.util.find_spec("backend") is not None:
        return {"python": python, "root": str(Path(__file__).resolve().parent.parent)}
    return None


STARTING = "starting or restarting"           # what the backend's control process answers until its worker is up


def _running(port: int, quick: float, wait: float = 0.0, locked: Optional[list] = None) -> Optional["launch.Session"]:
    """The backend on this port, or None. One that says it is still starting is given `wait` more seconds: it is there, and a second one
    over the same folder would take its jobs. The port of one that asks for its key goes into `locked`."""
    conn = Connection(f"http://127.0.0.1:{port}")
    try:
        health = launch.wait_healthy(conn, quick)
    except launch.KeyNeeded:
        if locked is not None:
            locked.append(port)
        return None
    except RuntimeError as exc:
        if not wait or STARTING not in str(exc):
            return None
        try:
            health = launch.wait_healthy(conn, wait)
        except RuntimeError:
            return None
    if not isinstance(health, dict) or "backend_version" not in health:
        return None                              # something else lives on that port
    return launch.Session(conn, "local")


def find(state: Path, install_file: Path, *, quick: float = 0.6, start_wait: float = 120.0,
         ssh_known_hosts: Optional[Path] = None, python: str = sys.executable,
         reach_remote: Optional[Callable[[dict], "launch.Session"]] = None,
         default_port: int = DEFAULT_PORT, remote_too: bool = True) -> Found:
    """`remote_too` off: only this computer is looked at."""
    memory = Memory(state)
    seen = memory.get()
    found = Found()

    here = installed_backend(install_file, python)
    said = alone.note(Path(here["root"]).expanduser() / "state", "backend") if here else ""      # the port of the backend that last ran on that folder
    ports, locked = list(dict.fromkeys([default_port, *([int(said)] if said.isdigit() else []), *seen.get("ports", [])])), []
    for port in ports:
        session = _running(port, quick, start_wait, locked)
        if session is not None:
            found.session, found.how = session, "running"
            found.tried.append(f"Found a backend running on this computer (port {port}).")
            return found
    if locked:
        found.tried.append(f"A backend runs on this computer (port {locked[0]}) and asks for its key. Paste the link it printed into Settings ▸ Backend.")
    else:
        found.tried.append("No backend is running on this computer.")

    if locked:
        pass                                     # a second one could take the jobs of the one that is there
    elif here is not None:
        try:
            session = launch.local(Path(here["root"]).expanduser(), python=here["python"], wait=start_wait)
        except Exception as exc:  # noqa: BLE001  any failure here is a line for the person, not a crash
            found.tried.append(f"The backend installed here did not start: {exc}")
        else:
            found.session, found.how = session, "started"
            found.tried.append("Started the backend installed on this computer.")
            return found
    else:
        found.tried.append("No backend is installed on this computer.")

    remote = seen.get("remote") if remote_too else None
    if remote:
        try:
            session = (reach_remote or (lambda r: reach(r, ssh_known_hosts)))(remote)
        except Exception as exc:  # noqa: BLE001
            found.tried.append(f"The last remote backend ({describe(remote)}) did not answer: {exc}")
        else:
            session.remote = remote
            found.session, found.how = session, "remote"
            found.tried = [f"Reconnected to {describe(remote)}."]      # the local misses were only how it got here, not news
            return found
    return found


def describe(remote: dict) -> str:
    if remote.get("kind") == "ssh":
        who = f"{remote['user']}@" if remote.get("user") else ""
        port = f" port {remote['port']}" if remote.get("port") else ""
        return f"{who}{remote['host']}{port} over SSH"
    return str(remote.get("address", "a link")).split("?")[0]          # the key in the link is a password: never shown


class NewHost(RuntimeError):
    """An SSH machine never seen before, or one with another key than last time: its fingerprints go to the person, who accepts them or not."""

    def __init__(self, host: str, keys, changed: bool = False):
        super().__init__((f"{host} shows another key than last time. That is normal for a new rental at the same address. If it is still the same "
                          f"machine, do not connect: someone may be in between. " if changed else f"FunUI has not connected to {host} before. ")
                         + "Compare its fingerprints with what your provider shows, then accept them to connect.")
        self.keys, self.changed = keys, changed


def reach(remote: dict, known_hosts: Optional[Path], trust: Optional[List[str]] = None) -> "launch.Session":
    """Open a remote. A new SSH host connects only when `trust` lists exactly the fingerprints it shows now;
    otherwise NewHost carries them back for the person to see. A remembered remote is opened with no trust,
    so it never accepts a key on its own."""
    if remote.get("kind") == "ssh":
        if shutil.which("ssh") is None:
            raise RuntimeError("this computer has no ssh command")
        from .tunnel import Target
        target = Target(host=remote["host"], user=remote.get("user", ""), port=remote.get("port"),
                        server_port=remote.get("server_port", DEFAULT_PORT), identity=remote.get("identity", ""), jump=remote.get("jump", ""))
        seen = []

        def confirm(keys, changed):
            seen[:] = [keys, changed]
            return trust is not None and sorted(k.fingerprint for k in keys) == sorted(trust)

        from .tunnel import TunnelError
        try:
            return launch.ssh(target, known_hosts, confirm=confirm, wait=10.0)
        except TunnelError as exc:
            if exc.reason == "declined" and seen:
                raise NewHost(target.host, *seen) from None
            raise
    if remote.get("kind") == "url":
        return launch.url(remote["address"], remote.get("key", ""), wait=10.0)
    raise RuntimeError("it was saved in a form this version does not know")
