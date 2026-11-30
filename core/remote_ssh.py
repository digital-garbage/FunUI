"""The SSH side of Remote Instance: log in, open a tunnel, find ComfyUI and FunUI on the remote machine, bring FunUI there
to the same version as this one, restart ComfyUI there when that changed it.

Everything here is plain functions over a connected `paramiko` client, so the steps can be tested against a small SSH server
in-process. Nothing here knows about aiohttp or the page.
"""
from __future__ import annotations

import json
import os
import shlex
import uuid
import socket
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

try:                                        # paramiko is in requirements.txt; a machine without it learns that when it connects
    import paramiko
except ImportError:                         # pragma: no cover
    paramiko = None

# Where ComfyUI usually listens, in the order worth asking.
DEFAULT_PORTS = (8188, 8189, 8190, 8187, 8000, 8080, 8888, 7860, 3000, 5000, *range(8180, 8200))


class RemoteError(RuntimeError):
    """A failure whose message is a sentence a person can act on."""


@dataclass
class Login:
    host: str
    port: int = 22
    user: str = "root"
    key: str = ""
    password: str = ""
    trust_new: bool = False         # the person saw the host key change and accepts the new one


def _fingerprint(key) -> str:
    try:
        import base64, hashlib
        return "SHA256:" + base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip("=")
    except Exception:                       # noqa: BLE001 -- only a nicety in a sentence
        return ""


def reason(exc: BaseException) -> str:
    """What went wrong, as a sentence."""
    if isinstance(exc, RemoteError):
        return str(exc)
    if paramiko is not None:
        if isinstance(exc, paramiko.BadAuthenticationType) or isinstance(exc, paramiko.AuthenticationException):
            return "The server refused the login. Check the user name and the key or password."
        if isinstance(exc, paramiko.BadHostKeyException):
            seen = _fingerprint(getattr(exc, "key", None))
            return (f"The key of {exc.hostname} is not the one FunUI saw the first time" + (f" (it now shows {seen})" if seen else "") + ". "
                    "A new machine on the same address does this, and so does someone sitting between you and it. "
                    "Only if you know it is the same machine, press Trust the new key.")
        if isinstance(exc, paramiko.SSHException) and ("expected" in str(exc).lower() and "encountered" in str(exc).lower() or "encrypted" in str(exc).lower()):
            return "That key file has a passphrase, or the passphrase is wrong. Put the passphrase in the password field."
        if isinstance(exc, paramiko.PasswordRequiredException):
            return "That key file has a passphrase. Put the passphrase in the password field."
        if isinstance(exc, paramiko.ssh_exception.NoValidConnectionsError):
            return "Nothing answers on that address and port. Is the machine on, and is SSH on that port?"
        if isinstance(exc, paramiko.SSHException) and "not a valid" in str(exc).lower():
            return "The key file could not be read as a private key."
    if isinstance(exc, FileNotFoundError):
        return "The key file was not found."
    if isinstance(exc, (socket.timeout, TimeoutError)):
        return "Could not reach that address."
    if isinstance(exc, socket.gaierror):
        return "That address does not resolve."
    if isinstance(exc, ConnectionRefusedError):
        return "Nothing answers on that address and port. Is the machine on, and is SSH on that port?"
    text = str(exc).strip()
    return text.splitlines()[-1] if text else "The SSH connection failed."


def connect(login: Login, known=None):
    if paramiko is None:
        raise RemoteError("The SSH library is missing. Install it with: pip install paramiko")
    if not login.host.strip():
        raise RemoteError("Fill in the host.")
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())        # first contact is trusted, like ssh's accept-new; the key is kept...
    if known is not None:
        known = Path(known)
        try:
            if known.exists():
                client.load_host_keys(str(known))                      # ...and a different key later is refused (BadHostKeyException)
        except Exception as exc:                                       # noqa: BLE001 -- a pin file nobody can read is the same as none: start clean, it is written again below
            from . import log
            log.alert("Remote Instance", f"The file that remembers the keys of remote machines could not be read ({exc}), so every machine is trusted afresh the next time it is connected.")
            known.unlink(missing_ok=True)
            client = paramiko.SSHClient()
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        if login.trust_new:                                            # the person accepts the new key: the old one goes
            keys = client.get_host_keys()
            host, port = login.host.strip(), int(login.port or 22)
            for name in (host, f"[{host}]:{port}"):
                if name in keys:
                    del keys[name]
    explicit = bool(login.key or login.password)
    try:
        client.connect(
            login.host.strip(), port=int(login.port or 22), username=login.user.strip() or "root",
            password=None if login.key else login.password or None, key_filename=str(Path(login.key).expanduser()) if login.key else None,
            passphrase=login.password or None if login.key else None,
            look_for_keys=not explicit, allow_agent=not explicit, timeout=12, banner_timeout=12, auth_timeout=12,
        )
    except Exception as exc:                # noqa: BLE001 -- turned into a sentence
        client.close()
        raise RemoteError(reason(exc)) from exc
    client.get_transport().set_keepalive(15)
    if known is not None:
        try:
            known.parent.mkdir(parents=True, exist_ok=True)
            client.save_host_keys(str(known))
            known.chmod(0o600)
        except OSError:
            from . import log
            log.alert("Remote Instance", "The key of that machine could not be saved, so a changed key will not be noticed next time.")
    return client


def alive(client) -> bool:
    t = client.get_transport() if client else None
    return bool(t and t.is_active())


def ping(client, timeout: float = 5, port: int = 0) -> bool:
    """Does the remote machine still answer? A link can die without anyone being told. With `port` (the local end of the tunnel) the
    tunnel itself is asked too: a server that still runs commands but no longer carries connections is as good as gone."""
    try:
        code, _o, _e = run(client, "true", timeout=timeout)
        if code != 0:
            return False
    except Exception:                       # noqa: BLE001
        return False
    if port:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=timeout) as probe:
                probe.settimeout(timeout)
                probe.sendall(b"GET /system_stats HTTP/1.0\r\n\r\n")
                return bool(probe.recv(1))
        except OSError:
            return False
    return True


def run(client, command: str, timeout: float = 60, raw: bool = False):
    """(exit code, stdout, stderr). stdout is text unless raw."""
    _in, out, err = client.exec_command(command, timeout=timeout)
    data = out.read()
    code = out.channel.recv_exit_status()
    e = err.read().decode("utf-8", "replace")
    return code, (data if raw else data.decode("utf-8", "replace")), e


class Forward:
    """A listener on 127.0.0.1 whose every connection is carried to `host:port` on the remote machine."""

    def __init__(self, transport, host: str, port: int):
        self.transport, self.host, self.port = transport, host, port
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(32)
        self.local_port = self.sock.getsockname()[1]
        self._open = []
        self._guard = threading.Lock()
        self._closed = False
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while not self._closed:
            try:
                conn, addr = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._carry, args=(conn, addr), daemon=True).start()       # a slow far side holds up only its own connection

    def _carry(self, conn, addr):
        try:
            chan = self.transport.open_channel("direct-tcpip", (self.host, self.port), addr, timeout=15)
        except Exception:                   # noqa: BLE001 -- the far side refused or never answered: drop this one connection
            conn.close()
            return
        with self._guard:
            self._open = [s for s in self._open if not _finished(s)] + [conn, chan]      # what has ended is let go
        for a, b in ((conn, chan), (chan, conn)):
            threading.Thread(target=_pump, args=(a, b), daemon=True).start()

    def close(self):
        self._closed = True
        for s in [self.sock, *self._open]:
            shut(s)


def _finished(s) -> bool:
    try:
        return bool(getattr(s, "closed", False)) or s.fileno() == -1
    except Exception:                       # noqa: BLE001
        return True


def _pump(src, dst):
    try:
        while True:
            data = src.recv(65536)
            if not data:
                break
            dst.sendall(data)
    except Exception:                       # noqa: BLE001 -- either end closing is the normal ending
        pass
    for s in (src, dst):
        shut(s)


def shut(s) -> None:
    """Close a socket or channel so the thread blocked reading it wakes and the far end is told: close() alone leaves a
    blocked recv() holding the connection open."""
    for how in ("shutdown", "close"):
        try:
            getattr(s, how)(socket.SHUT_RDWR) if how == "shutdown" else s.close()
        except Exception:                   # noqa: BLE001
            pass


_direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))           # the tunnel is on this computer: never through a proxy from the environment


def http_get_json(port: int, path: str, timeout: float = 6):
    """GET through a local tunnel port; the parsed JSON, or None for anything but a clean answer."""
    try:
        with _direct.open(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:                       # noqa: BLE001
        return None


# ---------------------------------------------------------------- finding ComfyUI

def scan_script(extra=()) -> str:
    """The shell loop run on the remote machine: prints each port where ComfyUI answers."""
    ports = " ".join(str(p) for p in [*extra, *DEFAULT_PORTS])
    return ("for p in %s; do if (command -v curl >/dev/null && curl -s -m 2 http://127.0.0.1:$p/system_stats "
            "|| wget -q -T 2 -O - http://127.0.0.1:$p/system_stats) 2>/dev/null | grep -q comfyui_version; then echo $p; fi; done" % ports)


def comfy_ports(client, extra=()) -> list[int]:
    _code, out, _err = run(client, scan_script(extra), timeout=90)
    return [int(x) for x in out.split() if x.isdigit()]


@dataclass
class Comfy:
    port: int
    pid: int | None = None
    folder: str = ""            # where main.py is
    cwd: str = ""
    exe: str = ""               # the python running it
    argv: tuple = ()
    env: tuple = ()


def describe_comfy(client, port: int, stats: dict | None) -> Comfy:
    """Folder, python, arguments and environment of the ComfyUI listening on `port`: all of it is needed to start it again."""
    found = Comfy(port=port)
    argv = ((stats or {}).get("system") or {}).get("argv") or []
    if argv:
        found.folder = str(Path(argv[0]).parent) if argv[0].endswith(".py") and argv[0].startswith("/") else ""     # "main.py" is relative to a folder only the process knows
    _c, out, _e = run(client, f"ss -ltnp 'sport = :{port}' 2>/dev/null | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2 || true")
    pid = out.strip()
    if not pid:
        _c, out, _e = run(client, f"lsof -nP -iTCP:{port} -sTCP:LISTEN -t 2>/dev/null | head -1 || true")
        pid = out.strip()
    if pid.isdigit():
        found.pid = int(pid)
        _c, out, _e = run(client, f"readlink /proc/{pid}/exe; readlink /proc/{pid}/cwd")
        lines = out.splitlines()
        found.exe = lines[0] if lines else ""             # a venv's python links to the base one: the path it was started by is the one with ComfyUI's packages
        found.cwd = lines[1] if len(lines) > 1 else ""
        _c, raw, _e = run(client, f"cat /proc/{pid}/cmdline", raw=True)
        found.argv = tuple(x.decode("utf-8", "replace") for x in (raw[:-1] if raw.endswith(b"\0") else raw).split(b"\0")) if raw else ()      # an empty argument stays: it is the value of a flag
        _c, raw, _e = run(client, f"cat /proc/{pid}/environ", raw=True)
        found.env = tuple(x.decode("utf-8", "replace") for x in raw.split(b"\0") if b"=" in x)
        if found.argv and found.argv[0].startswith("/") and os.path.basename(found.argv[0]).startswith("python"):
            found.exe = found.argv[0]
        elif found.argv and os.path.basename(found.argv[0]).startswith("python") and found.env:
            _c, out, _e = run(client, _find_program(found.env, found.argv[0], found.cwd))              # started as plain "python" from an activated venv: the one that name meant to that process
            if out.strip().startswith("/"):
                found.exe = out.strip().splitlines()[0]
        if not found.folder and found.argv:
            main = next((a for a in found.argv if a.endswith("main.py")), "")
            if main and (main.startswith("/") or found.cwd):
                found.folder = str(Path(main if main.startswith("/") else f"{found.cwd}/{main}").parent)
    return found


# ---------------------------------------------------------------- FunUI on the remote machine

def find_funui(client, comfy_folder: str) -> str:
    """The folder of FunUI inside ComfyUI's custom_nodes on the remote machine, or ''."""
    cmd = f"grep -l 'name = \"ComfyUI-FunPack\"' {shlex.quote(comfy_folder)}/custom_nodes/*/pyproject.toml 2>/dev/null | head -1"
    _c, out, _e = run(client, cmd)
    return str(Path(out.strip()).parent) if out.strip() else ""


def bring_funui_here(client, comfy_folder: str, funui_dir: str, repo_url: str, branch: str, say) -> tuple[str, bool]:
    """Make FunUI on the remote machine a checkout of `branch` from `repo_url`: clone it when missing, switch and pull when not.
    Returns (folder, changed): changed is True when files were added or moved, so ComfyUI there has to start again."""
    q = shlex.quote
    if not funui_dir:
        say("Downloading FunUI onto the remote machine")
        target = f"{comfy_folder}/custom_nodes/FunUI"
        code, _o, err = run(client, f"git clone -q --depth 50 -b {q(branch)} {q(repo_url)} {q(target)}", timeout=600)
        if code:
            raise RemoteError("FunUI could not be downloaded on the remote machine: " + (err.strip().splitlines() or ["git failed"])[-1])
        funui_dir, changed = target, True
    else:
        say("Updating FunUI on the remote machine")
        _c, before, _e = run(client, f"git -C {q(funui_dir)} rev-parse HEAD")
        steps = (f"git -C {q(funui_dir)} fetch -q origin {q(branch)} && "
                 f"(git -C {q(funui_dir)} checkout -q {q(branch)} 2>/dev/null || git -C {q(funui_dir)} checkout -q -b {q(branch)} FETCH_HEAD) && "
                 f"git -C {q(funui_dir)} merge -q --ff-only FETCH_HEAD")
        code, _o, err = run(client, steps, timeout=300)
        if code:
            raise RemoteError("FunUI on the remote machine could not be updated: " + (err.strip().splitlines() or ["git failed"])[-1]
                              + " (local edits there? FunUI stays as it was)")
        _c, after, _e = run(client, f"git -C {q(funui_dir)} rev-parse HEAD")
        changed = before.strip() != after.strip()
    return funui_dir, changed


def install_requirements(client, funui_dir: str, python: str, say):
    say("Installing FunUI's requirements there")
    code, _o, err = run(client, f"{shlex.quote(python or 'python3')} -m pip install -q -r {shlex.quote(funui_dir)}/requirements.txt", timeout=900)
    if code:
        raise RemoteError("FunUI's requirements did not install on the remote machine: " + (err.strip().splitlines() or ["pip failed"])[-1])


def _find_program(env, program: str, cwd: str = "") -> str:
    """The command that prints where `program` is found with the environment `env`, from the folder `cwd` the process runs in (a path, or nothing)."""
    return f"{'cd ' + shlex.quote(cwd) + ' && ' if cwd else ''}env -i {' '.join(shlex.quote(e) for e in env)} sh -c 'command -v \"$0\"' {shlex.quote(program)} 2>/dev/null"


def restart_comfy(client, comfy: Comfy, say, wait: float = 120):
    """Stop the ComfyUI process and start it again with the same arguments, folder and environment."""
    if not (comfy.pid and comfy.argv and comfy.cwd and comfy.env):
        raise RemoteError("FunUI is in place on the remote machine, but ComfyUI there could not be restarted from here. Restart it there, then connect again.")
    q = shlex.quote
    if not run(client, _find_program(comfy.env, comfy.argv[0], comfy.cwd), timeout=20)[1].strip():         # nothing is stopped yet: a program that is gone cannot start it again
        raise RemoteError(f"ComfyUI on the remote machine runs from {comfy.argv[0]}, which is not there any more, so ComfyUI was left running as it is. Restart it there, then connect again.")
    gone = [a for a in comfy.argv[1:] if a.endswith(".py") and not a.startswith("-")]
    if gone and run(client, f"cd {q(comfy.cwd)} && test -f {q(gone[0])}", timeout=20)[0]:
        raise RemoteError(f"ComfyUI on the remote machine was started from {gone[0]}, which is not there any more, so ComfyUI was left running as it is. Restart it there, then connect again.")
    say("Restarting ComfyUI on the remote machine")
    env = " ".join(q(e) for e in comfy.env)
    cmd = " ".join(q(a) for a in comfy.argv)
    envfile = "funui_restart.sh"             # the environment (tokens among it) goes through a private file, never onto a command line that lives as long as ComfyUI
    end_mark = "FUNUI_ENV_END_" + uuid.uuid4().hex                  # no value of the environment can be this line
    code, _o, err = run(client, f"cd {q(comfy.cwd)} && umask 077 && cat > {envfile} <<'{end_mark}'\nrm -f {envfile}\nexec env -i {env} {cmd}\n{end_mark}", timeout=20)
    if code:                                 # nothing was stopped yet: ComfyUI there keeps running as it was
        raise RemoteError("ComfyUI on the remote machine could not be restarted from here (" + (err.strip().splitlines() or ["its folder cannot be written"])[-1] + "). Restart it there, then connect again.")
    # One script that runs on the remote machine on its own (stop, wait, start): pressing Cancel here closes the connection, and
    # the machine must not be left with ComfyUI stopped and nothing to start it again.
    script = (f"kill {comfy.pid}; i=0; while kill -0 {comfy.pid} 2>/dev/null && [ $i -lt 40 ]; do sleep 1; i=$((i+1)); done; "
              f"kill -0 {comfy.pid} 2>/dev/null && kill -9 {comfy.pid}; "
              f"cd {q(comfy.cwd)} && . ./{envfile} > funui_restart.log 2>&1 < /dev/null")
    try:
        launched = run(client, f"command -v setsid > /dev/null 2>&1 && {{ setsid nohup sh -c {q(script)} > /dev/null 2>&1 < /dev/null & }}", timeout=20)[0]          # the script removes the environment file itself once it has read it
        if launched:
            run(client, f"rm -f {q(comfy.cwd)}/{envfile}", timeout=20)
            raise RemoteError("The restart could not be started on the remote machine (setsid is missing there): ComfyUI there is still running as it was. Restart it there, then connect again.")
        end = time.time() + wait
        while time.time() < end:                    # the old one must be gone first: while it shuts down it still answers on the port
            if "alive" not in run(client, f"kill -0 {comfy.pid} 2>/dev/null && ! grep -q '^State:[[:space:]]*Z' /proc/{comfy.pid}/status 2>/dev/null && echo alive", timeout=20)[1]:
                break
            time.sleep(1)
        while time.time() < end:
            if comfy.port in comfy_ports(client, [comfy.port]):
                return
            time.sleep(3)
    except RemoteError:
        raise
    except Exception as exc:                   # the link broke after the stop was launched: it carries on there without us
        raise RemoteError("The connection was lost while ComfyUI was being restarted on the remote machine. It may have been stopped there; if so it starts again by itself. Wait a minute, check it there, then connect again.") from exc
    if "alive" in run(client, f"kill -0 {comfy.pid} 2>/dev/null && ! grep -q '^State:[[:space:]]*Z' /proc/{comfy.pid}/status 2>/dev/null && echo alive", timeout=20)[1]:
        raise RemoteError("ComfyUI on the remote machine was told to stop but had not stopped when the time ran out. The restart goes on there by itself: wait a minute, check it there, then connect again.")
    raise RemoteError("ComfyUI was stopped on the remote machine and did not come back in time. See funui_restart.log in its folder, or start it there yourself.")

