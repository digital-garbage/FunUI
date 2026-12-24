"""First contact with an SSH host: read its keys, show their fingerprints, keep the ones the person accepts.

Accepted keys go into FunUI's own known_hosts file (the person's ~/.ssh/known_hosts is
read too, never written). Nothing here accepts a key by itself.
"""

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List

from .tunnel import Target


@dataclass
class HostKey:
    line: str           # the known_hosts line
    kind: str           # ssh-ed25519, ecdsa-sha2-nistp256, ssh-rsa
    fingerprint: str    # SHA256:...


def _config(target: Target, ssh: str = "ssh") -> List[str]:
    """What ssh itself would use for this machine, ~/.ssh/config included, a line for each option."""
    from .tunnel import check_target, way
    check_target(target)
    args = [ssh, "-G", *way(target), "--", target.host]
    try:
        out = subprocess.run(args, capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        out = ""
    return out.splitlines()


def resolve(target: Target, ssh: str = "ssh"):
    """(hostname, port) as ssh itself would use them, ~/.ssh/config included."""
    host, port = target.host, target.port or 22
    for line in _config(target, ssh):
        key, _, value = line.partition(" ")
        if key == "hostname" and value:
            host = value.strip()
        elif key == "port" and value.strip().isdigit():
            port = int(value)
    return host, port


def _host_field(host: str, port: int) -> str:
    return host if port == 22 else f"[{host}]:{port}"


def host_name(target: Target) -> str:
    """The host as a known_hosts file names it."""
    return _host_field(*resolve(target))


def _through(target: Target, ssh: str) -> bool:
    """Whether ssh reaches the machine through another one (ProxyJump, ProxyCommand), where ssh-keyscan cannot follow."""
    return any(key in ("proxyjump", "proxycommand") and value.strip() not in ("", "none")
               for key, _, value in (line.partition(" ") for line in _config(target, ssh)))


def _shown_behind(target: Target, ssh: str, timeout: int) -> List[str]:
    """The key a machine behind another one shows: ssh goes the whole way, notes the key in a file of its own and signs in as nobody."""
    from .tunnel import quiet_env, way
    with tempfile.TemporaryDirectory() as tmp:
        seen = Path(tmp) / "seen"
        args = [ssh, "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new", "-o", f'UserKnownHostsFile="{seen}"', "-o", "GlobalKnownHostsFile=/dev/null",
                "-o", "HashKnownHosts=no", "-o", "PreferredAuthentications=none", "-o", f"ConnectTimeout={timeout}", *way(target), "--",
                f"{target.user}@{target.host}" if target.user else target.host, "true"]
        try:
            said = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout * 3, env=quiet_env()).stderr
        except subprocess.TimeoutExpired:
            said = ""
        lines = seen.read_text().splitlines() if seen.exists() else []
    if not lines:
        why = (said.strip().splitlines() or ["no answer"])[-1]
        raise RuntimeError(f"{target.host} is reached through another machine, and that did not work: {why}. Connect to the machine in between once in a "
                           "terminal with ssh, so its key is accepted there, then connect here again.")
    return lines


def scan(target: Target, keyscan: str = "ssh-keyscan", keygen: str = "ssh-keygen", timeout: int = 10, ssh: str = "ssh") -> List[HostKey]:
    if _through(target, ssh):
        shown = _shown_behind(target, ssh, timeout)
    else:
        host, port = resolve(target, ssh)
        shown = subprocess.run([keyscan, "-p", str(port), "-T", str(timeout), "--", host],
                               capture_output=True, text=True, timeout=timeout + 5).stdout.splitlines()
    keys = []
    for line in shown:
        if not line.strip() or line.startswith("#"):
            continue
        fp = subprocess.run([keygen, "-lf", "-"], input=line + "\n", capture_output=True, text=True, timeout=10)
        parts = fp.stdout.split()
        if len(parts) >= 2:
            keys.append(HostKey(line.strip(), line.split()[1], parts[1]))
    if not keys:
        raise RuntimeError(f"{target.host} did not show an SSH host key. Is the address and port right?")
    return keys


def accept(known_hosts: Path, keys: List[HostKey]) -> None:
    """Keep keys the person accepted (after seeing their fingerprints)."""
    known_hosts.parent.mkdir(parents=True, exist_ok=True)
    have = set(known_hosts.read_text().splitlines()) if known_hosts.exists() else set()
    with open(known_hosts, "a") as f:
        for k in keys:
            if k.line not in have:
                f.write(k.line + "\n")


def forget(known_hosts: Path, target: Target) -> int:
    """Remove a host's accepted keys (for example a new rental at the same address). Returns how many."""
    if not known_hosts.exists():
        return 0
    host = host_name(target)
    lines = known_hosts.read_text().splitlines()
    keep = [l for l in lines if not l.split() or host not in l.split()[0].split(",")]
    tmp = known_hosts.with_name(known_hosts.name + ".tmp")
    tmp.write_text("".join(l + "\n" for l in keep))
    import os
    os.replace(tmp, known_hosts)
    return len(lines) - len(keep)
