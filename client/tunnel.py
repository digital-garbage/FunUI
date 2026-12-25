"""Mode 2: reach a server on another machine through an SSH tunnel the client opens itself.

Uses the system's own `ssh`, so the person's keys, agent and ~/.ssh/config work
as they do in a terminal. The server stays bound to loopback on its machine;
through the tunnel it looks local, and SSH is what protects it. When the tunnel
drops, it is opened again; a job on the server keeps running meanwhile.
"""

import collections
import os
import shlex
import shutil
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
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
    port: Optional[int] = None    # None: whatever ~/.ssh/config says (22 when it says nothing)
    server_port: int = 8190       # the FunUI server's port on that machine
    identity: str = ""
    jump: str = ""                # another machine to go through first, as ssh -J takes it: user@host:port, several with commas
    extra: List[str] = field(default_factory=list)


class TunnelError(RuntimeError):
    def __init__(self, message: str, reason: str = ""):
        super().__init__(message)
        self.reason = reason          # "unknown_host", "host_key_changed", "auth" or ""


# Host keys are always verified (a firm v6 rule): FunUI never connects to a machine whose key
# it has not seen and the person has not accepted. The first connection shows the key's
# fingerprint and asks; a key that later changes is refused, never replaced on its own.
# Any extra option touching how host keys are checked is refused, however it is spelled.
FORBIDDEN = ("stricthostkeychecking", "userknownhostsfile", "globalknownhostsfile", "knownhostscommand",
             "hostkeyalias", "verifyhostkeydns", "checkhostip")


def check_target(target: Target) -> None:
    for name, value in (("host", target.host), ("user", target.user)):
        if value.startswith("-") or any(c.isspace() or c in "\x00'\"`$;|&<>" for c in value):
            raise TunnelError(f"The {name} {value!r} is not a valid SSH {name}.", "bad_target")
    if target.jump.startswith("-") or any(c.isspace() or c in "\x00'\"`$;|&<>%" for c in target.jump):
        raise TunnelError(f"The jump host {target.jump!r} is not a valid SSH address.", "bad_target")
    if not target.host:
        raise TunnelError("No host is given.", "bad_target")
    for option in target.extra:
        squashed = "".join(option.split()).replace('"', "").replace("'", "").lower()
        if any(f in squashed for f in FORBIDDEN):
            raise TunnelError("FunUI always checks the server's host key; that option is refused.", "forbidden")


def quiet_env() -> dict:
    """ssh's environment here: the ssh it starts for a jump host asks nothing in the terminal the app runs in, where nobody would see it."""
    return {**os.environ, "SSH_ASKPASS": shutil.which("false") or "/bin/false", "SSH_ASKPASS_REQUIRE": "force"}


def way(target: Target) -> List[str]:
    """The options that say how the machine is reached."""
    return (["-p", str(target.port)] if target.port else []) + (["-J", target.jump] if target.jump else []) + (["-i", target.identity] if target.identity else [])


def locked_key(target: Target, ssh: str = "ssh") -> str:
    """The key file ssh would use that has a passphrase, or "": ssh cannot ask for one here."""
    files = [target.identity] if target.identity else []
    try:
        if not files:
            out = subprocess.run([ssh, "-G", "--", target.host], capture_output=True, text=True, timeout=10).stdout
            files = [line.partition(" ")[2].strip() for line in out.splitlines() if line.startswith("identityfile ")]
        for name in files:
            path = Path(name).expanduser()
            if path.is_file():
                got = subprocess.run(["ssh-keygen", "-y", "-P", "", "-f", str(path)], capture_output=True, text=True, timeout=10)
                if got.returncode != 0 and "passphrase" in got.stderr.lower():
                    return name
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def _quote(path: str) -> str:
    return '"' + path.replace('"', "") + '"' if any(c.isspace() for c in path) else path


def command(target: Target, local_port: int, ssh: str = "ssh", known_hosts: str = "") -> List[str]:
    check_target(target)
    files = " ".join(_quote(x) for x in (known_hosts, "~/.ssh/known_hosts") if x)
    cmd = [ssh, "-N", "-T",
           "-L", f"127.0.0.1:{local_port}:127.0.0.1:{target.server_port}",
           "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
           "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", f"UserKnownHostsFile={files}"]
    cmd += way(target) + list(target.extra)
    cmd += ["--", f"{target.user}@{target.host}" if target.user else target.host]
    return cmd


class Tunnel:
    def __init__(self, target: Target, ssh: Optional[str] = None, local_port: Optional[int] = None,
                 known_hosts: str = ""):
        self.target = target
        self.known_hosts = known_hosts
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
        self.proc = subprocess.Popen(command(self.target, self.local_port, self.ssh, self.known_hosts), stdin=subprocess.DEVNULL,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=quiet_env())
        lines = collections.deque(maxlen=200)
        proc = self.proc

        def drain():                       # ssh's messages are read all the time, so a full pipe never stalls it
            for raw in iter(proc.stderr.readline, b""):
                lines.append(raw.decode("utf-8", "replace").rstrip())

        reader = threading.Thread(target=drain, daemon=True, name="funui-ssh-log")
        reader.start()
        self.log = lines
        end = time.monotonic() + wait
        while time.monotonic() < end:
            if self.proc.poll() is not None:
                reader.join(2)
                err = "\n".join(lines).strip()
                self.last_error = err.splitlines()[-1] if err else f"ssh stopped with code {self.proc.returncode}"
                if "IDENTIFICATION HAS CHANGED" in err:
                    raise TunnelError(f"The host key of {self.target.host} has changed since you accepted it. FunUI "
                                      "will not connect: it may be a different machine. If you know why (a new "
                                      "computer at the same address), connect to it again by hand and accept the new key.",
                                      "host_key_changed")
                if "Host key verification failed" in err or "No ED25519 host key is known" in err or "host key is known" in err:
                    raise TunnelError(f"FunUI has not seen {self.target.host} before. Check its fingerprint and accept it "
                                      "to connect.", "unknown_host")
                if "Permission denied" in err:
                    locked = locked_key(self.target, self.ssh)
                    if locked:
                        raise TunnelError(f"{self.target.host} refused the connection. The key {locked} has a passphrase, which FunUI cannot ask for: "
                                          f"type ssh-add {locked} in a terminal once, then connect again.", "auth")
                    raise TunnelError(f"The SSH connection to {self.target.host} failed: {self.last_error}", "auth")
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

    MAX_TRIES = 10                        # failed reopenings in a row (about five minutes) before a dead machine is left alone
    gave_up = False

    def _keep(self) -> None:
        delay, failed = 1.0, 0
        while not self._stop.is_set():
            if self.proc is not None and self.proc.poll() is None:
                self._stop.wait(1.0)
                continue
            if self._stop.wait(delay):
                return
            try:
                self._spawn(20.0)
                delay, failed = 1.0, 0
            except TunnelError as exc:
                if exc.reason in ("host_key_changed", "unknown_host", "forbidden"):
                    return                       # never retried: the person must decide
                failed += 1
                if failed >= self.MAX_TRIES:
                    self.gave_up = True          # a destroyed rental is not called again for as long as the app runs
                    return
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
        return " ".join(shlex.quote(c) for c in command(self.target, self.local_port, self.ssh, self.known_hosts))
