"""First contact with an SSH host: read its keys, show their fingerprints, keep the ones the person accepts.

Accepted keys go into FunUI's own known_hosts file (the person's ~/.ssh/known_hosts is
read too, never written). Nothing here accepts a key by itself.
"""

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List

from .tunnel import Target


@dataclass
class HostKey:
    line: str           # the known_hosts line
    kind: str           # ssh-ed25519, ecdsa-sha2-nistp256, ssh-rsa
    fingerprint: str    # SHA256:...


def resolve(target: Target, ssh: str = "ssh"):
    """(hostname, port) as ssh itself would use them, ~/.ssh/config included."""
    from .tunnel import check_target
    check_target(target)
    args = [ssh, "-G"] + (["-p", str(target.port)] if target.port else []) + ["--", target.host]
    try:
        out = subprocess.run(args, capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        out = ""
    host, port = target.host, target.port or 22
    for line in out.splitlines():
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


def scan(target: Target, keyscan: str = "ssh-keyscan", keygen: str = "ssh-keygen", timeout: int = 10) -> List[HostKey]:
    host, port = resolve(target)
    out = subprocess.run([keyscan, "-p", str(port), "-T", str(timeout), "--", host],
                         capture_output=True, text=True, timeout=timeout + 5)
    keys = []
    for line in out.stdout.splitlines():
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
