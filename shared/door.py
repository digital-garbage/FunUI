"""An https way into this machine from other machines: the certificate it uses, the ports a rental forwards, and the address to open.
Light on purpose (no torch): the app and the backend's control process both use it."""

import hashlib
import ipaddress
import os
import socket
from pathlib import Path

DIRECT_PORT = 8191                   # where a door opens when nothing else is said


def forwarded(env=None) -> list:
    """Every (port here, public "ip:port") the rental forwards, from the provider's own variables, port 8191 first: Vast.ai
    (PUBLIC_IPADDR, VAST_TCP_PORT_<n>) and RunPod (RUNPOD_PUBLIC_IP, RUNPOD_TCP_PORT_<n>). SSH's port is left out. The first one free
    here becomes the door, so a forward the person opened for something else serves when nothing listens on it."""
    env = os.environ if env is None else env
    found = []
    for ip_name, prefix in (("PUBLIC_IPADDR", "VAST_TCP_PORT_"), ("RUNPOD_PUBLIC_IP", "RUNPOD_TCP_PORT_")):
        ip = (env.get(ip_name) or "").strip()
        if not ip:
            continue
        for name, value in env.items():
            if name.startswith(prefix) and name[len(prefix):].isdigit() and str(value).strip().isdigit():
                here = int(name[len(prefix):])
                if here > 65535:                      # both providers' way to ask for one number inside and outside: the variable holds it
                    here = int(value)
                if here != 22:
                    found.append((here, f"{ip}:{str(value).strip()}"))
    found.sort(key=lambda d: (d[0] != DIRECT_PORT, d[0]))
    given = (env.get("FUNUI_DIRECT_ADDRESS") or "").strip()
    return [(DIRECT_PORT, given)] if given else found


def _pair(cert, key_file) -> bool:
    """Whether the key file holds the key this certificate was made for (a crash between the two writes leaves them apart)."""
    from cryptography.hazmat.primitives import serialization
    try:
        key = serialization.load_pem_private_key(Path(key_file).read_bytes(), None)
        same = serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
        return key.public_key().public_bytes(*same) == cert.public_key().public_bytes(*same)
    except (OSError, ValueError, TypeError):
        return False


def certificate(state: Path):
    """A door's own certificate and key (made once, kept in state/), as (cert file, key file, cert PEM, sha256 of the certificate).
    Traffic on the door is encrypted; a FunUI client trusts exactly this certificate, which it knows from the SSH connection or the link."""
    import datetime
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID
    state = Path(state)
    state.mkdir(parents=True, exist_ok=True)
    cert_file, key_file = state / "direct.crt", state / "direct.key"
    try:
        pem = cert_file.read_bytes()
        cert = x509.load_pem_x509_certificate(pem)
        ends = getattr(cert, "not_valid_after_utc", None) or cert.not_valid_after.replace(tzinfo=datetime.timezone.utc)      # older cryptography has only the naive one
        if key_file.is_file() and ends > datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=30) and _pair(cert, key_file):
            return cert_file, key_file, pem.decode(), hashlib.sha256(cert.public_bytes(serialization.Encoding.DER)).hexdigest()
    except (OSError, ValueError):
        pass
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "FunUI")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1)).not_valid_after(now + datetime.timedelta(days=3650)).sign(key, hashes.SHA256()))
    pem = cert.public_bytes(serialization.Encoding.PEM)
    secret = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    key_file.unlink(missing_ok=True)
    fd = os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)       # never readable by others, not even briefly
    with os.fdopen(fd, "wb") as f:
        f.write(secret)
    cert_file.write_bytes(pem)
    return cert_file, key_file, pem.decode(), hashlib.sha256(cert.public_bytes(serialization.Encoding.DER)).hexdigest()


def tls(state: Path):
    """The door's encryption, as (ssl context, cert PEM, sha256 of the certificate)."""
    import ssl
    cert_file, key_file, pem, fingerprint = certificate(state)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(str(cert_file), str(key_file))
    return context, pem, fingerprint


def own_address() -> str:
    """This machine's address on its network (nothing is sent: a UDP socket only picks the route); "" without a network."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))
            return s.getsockname()[0]
    except OSError:
        return ""


def internet_address(timeout: float = 4.0) -> str:
    """The address the internet sees this machine at, asked from a public service; "" when it does not answer."""
    import urllib.request
    try:
        with urllib.request.urlopen("https://checkip.amazonaws.com", timeout=timeout) as answer:
            return str(ipaddress.ip_address(answer.read(100).decode().strip()))
    except (OSError, ValueError):
        return ""


def _host(ip: str) -> str:
    return f"[{ip}]" if ":" in ip else ip


def ways_in(port: int = 0, name: str = "", env=None) -> list:
    """The ports a door may open on, best first, as (port here, [(address for the link, what to know about it)]).
    `port`: the one the person asked for (0: a port the rental forwards, else 8191). `name`: the address the person gave for the link."""
    rental = forwarded(env)
    if port:
        rental = [d for d in rental if d[0] == port]
    if rental:
        return [(here, [(name or public, "")]) for here, public in rental]
    here = port or DIRECT_PORT
    if name:
        return [(here, [(name if ":" in name.rsplit("]", 1)[-1] else f"{name}:{here}", "")])]
    own = own_address()
    try:
        private = not ipaddress.ip_address(own).is_global
    except ValueError:
        private = True
    out = [(f"{_host(own)}:{here}", "from the same network" if private else "")] if own else []
    seen = internet_address() if private else ""
    if seen:
        out.append((f"{_host(seen)}:{here}", f"from the internet, once port {here} is open and forwarded to this machine"))
    return [(here, out or [(f"<this machine's address>:{here}", "")])]


def tell(links, what: str) -> None:
    """Print the links of an open door as [(link, note)], then what to know about them."""
    print("To open it from another machine, use:", flush=True)
    for link, note in links:
        print(f"  {link}" + (f"   ({note})" if note else ""), flush=True)
    print(what, flush=True)


def shown(key: str, state: Path) -> str:
    """The key as it may be printed: itself on a terminal, else where to find it."""
    import sys
    return key if sys.__stdout__ is not None and sys.__stdout__.isatty() else f"<the key is in {Path(state) / 'key'}>"
