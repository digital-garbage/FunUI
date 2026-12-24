"""Mode 2 with a real OpenSSH server on this machine (skipped where sshd is not installed)."""

import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

pytest.importorskip("aiohttp")
pytest.importorskip("torch")

from client import launch  # noqa: E402
from client.hostkeys import accept, forget, scan  # noqa: E402
from client.tunnel import Target, Tunnel, TunnelError, free_port, port_open  # noqa: E402

SSHD = shutil.which("sshd") or ("/usr/sbin/sshd" if os.path.exists("/usr/sbin/sshd") else None)
pytestmark = pytest.mark.skipif(not (SSHD and shutil.which("ssh") and os.geteuid() == 0),
                                reason="needs OpenSSH and root to run a private sshd")


def keygen(path: Path, kind="ed25519"):
    subprocess.run(["ssh-keygen", "-q", "-t", kind, "-N", "", "-f", str(path)], check=True)


def start_sshd(d: Path, port: int, hostkey: Path, authorized: Path):
    cfg = d / "sshd_config"
    cfg.write_text(f"Port {port}\nListenAddress 127.0.0.1\nHostKey {hostkey}\nAuthorizedKeysFile {authorized}\n"
                   f"PasswordAuthentication no\nKbdInteractiveAuthentication no\nPermitRootLogin prohibit-password\n"
                   f"StrictModes no\nPidFile {d}/sshd.pid\nAllowTcpForwarding yes\nUsePAM no\n")
    Path("/run/sshd").mkdir(exist_ok=True)
    proc = subprocess.Popen([SSHD, "-D", "-e", "-f", str(cfg)], stderr=subprocess.PIPE)
    end = time.time() + 10
    while time.time() < end and not port_open(port):
        time.sleep(0.1)
    assert port_open(port), proc.stderr.read1().decode() if proc.poll() is not None else "sshd did not start"
    return proc


def test_mode2_tunnel_with_host_key_checks(tmp_path):
    d = tmp_path / "ssh"
    d.mkdir()
    hostkey, userkey = d / "host_ed25519", d / "user_ed25519"
    keygen(hostkey)
    keygen(userkey)
    (d / "authorized_keys").write_text((d / "user_ed25519.pub").read_text())
    port = free_port()
    sshd = start_sshd(d, port, hostkey, d / "authorized_keys")
    server = launch.local(tmp_path / "srv", extra=["--no-comfy-search", "--device", "cpu"], wait=120)
    known = tmp_path / "my client" / "known_hosts"                 # a folder name with a space
    target = Target("127.0.0.1", "root", port, int(server.conn.base.rsplit(":", 1)[1]), str(userkey))
    try:
        with pytest.raises(TunnelError) as err:                      # never seen: refused, not trusted
            Tunnel(target, known_hosts=str(known)).open(wait=10)
        assert err.value.reason == "unknown_host"
        keys = scan(target)
        assert keys and keys[0].fingerprint.startswith("SHA256:")
        shown = []
        with pytest.raises(TunnelError, match="not accepted"):
            launch.ssh(target, known, confirm=lambda k, changed: shown.append((k, changed)) or False)   # the person said no
        assert shown[0][1] is False and not known.exists()
        session = launch.ssh(target, known, confirm=lambda k, changed: True)               # the person said yes
        try:
            assert session.conn.health()["backend_version"].startswith("6.")
            import hashlib
            import os as _os
            blob = _os.urandom(300_000)
            src = d / "blob.bin"
            src.write_bytes(blob)
            session.conn.chunk = 50_000
            sha = session.conn.upload(src)
            assert session.conn.download(sha, d / "back.bin").read_bytes() == blob and hashlib.sha256(blob).hexdigest() == sha
        finally:
            session.close()
        assert known.exists()
        t = Tunnel(target, known_hosts=str(known))                                 # next time: no question
        t.open(wait=15)
        t.close()
        # the machine at that address now has another key: refused, never replaced on its own
        sshd.terminate()
        sshd.wait(5)
        hostkey.unlink()
        (d / "host_ed25519.pub").unlink()
        keygen(hostkey)
        sshd = start_sshd(d, port, hostkey, d / "authorized_keys")
        with pytest.raises(TunnelError) as err:
            Tunnel(target, known_hosts=str(known)).open(wait=10)
        assert err.value.reason == "host_key_changed"
        from client import find
        remote = {"kind": "ssh", "host": "127.0.0.1", "user": "root", "port": port, "server_port": target.server_port, "identity": str(userkey)}
        with pytest.raises(find.NewHost, match="another key than last time") as new:          # shown to the person, with a warning
            find.reach(remote, known)
        assert new.value.changed
        session = find.reach(remote, known, trust=[k.fingerprint for k in new.value.keys])      # accepted: the new key takes the old one's place
        session.close()
        Tunnel(target, known_hosts=str(known)).open(wait=15)
        assert forget(known, target) >= 1
    finally:
        server.close()
        sshd.terminate()


def test_a_machine_behind_another_one_shows_its_key_and_connects(tmp_path, monkeypatch):
    d = tmp_path / "ssh"
    d.mkdir()
    for name in ("host", "user", "jumphost", "locked"):
        keygen(d / name)
    subprocess.run(["ssh-keygen", "-q", "-p", "-P", "", "-N", "secret", "-f", str(d / "locked")], check=True)
    (d / "authorized_keys").write_text((d / "user.pub").read_text())
    (d / "j").mkdir()
    port, jump_port = free_port(), free_port()
    ends = [start_sshd(d, port, d / "host", d / "authorized_keys"), start_sshd(d / "j", jump_port, d / "jumphost", d / "authorized_keys")]
    ssh = tmp_path / "ssh.sh"                                     # the person's own ~/.ssh/config, which ssh reads from the account's home
    config = d / "config"
    config.write_text(f"Host bastion\n  HostName 127.0.0.1\n  Port {jump_port}\n  User root\n  IdentityFile {d}/user\n  UserKnownHostsFile {d}/known_jump\n"
                      f"Host inner\n  HostName 127.0.0.1\n  Port {port}\n  User root\n  ProxyJump bastion\n")
    ssh.write_text(f'#!/bin/sh\nexec {shutil.which("ssh")} -F {config} "$@"\n')
    ssh.chmod(0o755)
    known = tmp_path / "known_hosts"
    try:
        for target in (Target("inner", identity=str(d / "user")), Target("127.0.0.1", "root", port, identity=str(d / "user"), jump="bastion")):
            (d / "known_jump").unlink(missing_ok=True)
            known.unlink(missing_ok=True)
            with pytest.raises(RuntimeError, match="reached through another machine"):          # the one in between is not known yet: nothing waits for an answer
                scan(target, ssh=str(ssh))
            (d / "known_jump").write_text(f"[127.0.0.1]:{jump_port} " + " ".join((d / "jumphost.pub").read_text().split()[:2]) + "\n")
            keys = scan(target, ssh=str(ssh))
            assert [k.fingerprint for k in keys] == [subprocess.run(["ssh-keygen", "-lf", str(d / "host.pub")], capture_output=True, text=True).stdout.split()[1]]
            accept(known, keys)
            target.server_port = port                              # anything that listens: the tunnel itself is what is looked at
            tunnel = Tunnel(target, ssh=str(ssh), known_hosts=str(known))
            tunnel.open(wait=15)
            tunnel.close()
        with pytest.raises(TunnelError, match="has a passphrase.*ssh-add"):
            Tunnel(Target("127.0.0.1", "root", port, identity=str(d / "locked"), jump="bastion"), ssh=str(ssh), known_hosts=str(known)).open(wait=15)
    finally:
        for p in ends:
            p.terminate()
