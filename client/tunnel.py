"""Mode 2: reach a server on another machine through an SSH tunnel the client opens itself.

Uses the system's own `ssh`, so the person's keys, agent and ~/.ssh/config work
as they do in a terminal. The server stays bound to loopback on its machine;
through the tunnel it looks local, and SSH is what protects it. When the tunnel
drops, it is opened again; a job on the server keeps running meanwhile.
"""

import shlex
import shutil
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def port_open(port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


@dataclass
class Target:
    host: str                     # an address or a Host name from ~/.ssh/config
    user: str = ""
    port: int = 22
    server_port: int = 8190       # the FunUI server's port on that machine
    identity: str = ""
    extra: List[str] = field(default_factory=list)


class TunnelError(RuntimeError):
    pass


def command(target: Target, local_port: int, ssh: str = "ssh") -> List[str]:
    cmd = [ssh, "-N", "-T",
           "-L", f"127.0.0.1:{local_port}:127.0.0.1:{target.server_port}",
           "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
           "-o", "BatchMode=yes", "-p", str(target.port)]
    if target.identity:
        cmd += ["-i", target.identity]
    cmd += list(target.extra)
    cmd.append(f"{target.user}@{target.host}" if target.user else target.host)
    return cmd


class Tunnel:
    def __init__(self, target: Target, ssh: Optional[str] = None, local_port: Optional[int] = None):
        self.target = target
        self.ssh = ssh or shutil.which("ssh") or "ssh"
        self.local_port = local_port or free_port()
        self.proc: Optional[subprocess.Popen] = None
        self.last_error = ""
        self._stop = threading.Event()
        self._watch: Optional[threading.Thread] = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.local_port}"

    def _spawn(self, wait: float) -> None:
        self.proc = subprocess.Popen(command(self.target, self.local_port, self.ssh), stdin=subprocess.DEVNULL,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        end = time.monotonic() + wait
        while time.monotonic() < end:
            if self.proc.poll() is not None:
                err = (self.proc.stderr.read() or b"").decode("utf-8", "replace").strip()
                self.last_error = err.splitlines()[-1] if err else f"ssh stopped with code {self.proc.returncode}"
                raise TunnelError(f"The SSH connection to {self.target.host} failed: {self.last_error}")
            if port_open(self.local_port):
                return
            time.sleep(0.1)
        self.close_process()
        raise TunnelError(f"The SSH connection to {self.target.host} did not open within {wait:.0f} seconds.")

    def open(self, wait: float = 20.0) -> str:
        self._stop.clear()
        self._spawn(wait)
        self._watch = threading.Thread(target=self._keep, name="funui-tunnel", daemon=True)
        self._watch.start()
        return self.url

    def _keep(self) -> None:
        delay = 1.0
        while not self._stop.is_set():
            if self.proc is not None and self.proc.poll() is None:
                self._stop.wait(1.0)
                continue
            if self._stop.wait(delay):
                return
            try:
                self._spawn(20.0)
                delay = 1.0
            except TunnelError:
                delay = min(delay * 2, 30.0)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None and port_open(self.local_port)

    def close_process(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def close(self) -> None:
        self._stop.set()
        self.close_process()
        if self._watch is not None:
            self._watch.join(5)

    def describe(self) -> str:
        return " ".join(shlex.quote(c) for c in command(self.target, self.local_port, self.ssh))
