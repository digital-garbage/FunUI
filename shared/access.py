"""Who may talk to the app and to the backend: the key, and what counts as "this machine". Light on purpose (no torch)."""

import hmac
import ipaddress
import os
import secrets
from pathlib import Path
from typing import Optional

from aiohttp import web

COOKIE = "funui_key"
PROXY_HEADERS = ("cf-connecting-ip", "x-forwarded-for", "x-forwarded-host", "forwarded", "x-real-ip", "cf-ray")
LOCAL_NAMES = {"localhost", "127.0.0.1", "[::1]", "::1"}


def load_key(state: Path) -> str:
    path = Path(state) / "key"
    try:
        key = path.read_text().strip()
        if len(key) >= 32:
            return key
    except OSError:
        pass
    key = secrets.token_urlsafe(32)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("key.tmp")
    try:
        tmp.unlink()
    except OSError:
        pass
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)     # never readable by others, not even briefly
    with os.fdopen(fd, "w") as f:
        f.write(key)
    os.replace(tmp, path)
    return key


def _loopback(addr: Optional[str]) -> bool:
    try:
        return ipaddress.ip_address((addr or "").split("%")[0]).is_loopback
    except ValueError:
        return False


def is_local(request: web.Request) -> bool:
    """Came from this machine, straight, not through a proxy. The https door is for other machines: what comes through it never counts."""
    if request.secure:
        return False
    if not _loopback(request.remote):
        return False
    if any(h in request.headers for h in PROXY_HEADERS):
        return False
    host = (request.host or "").rsplit(":", 1)[0] if not (request.host or "").startswith("[") else request.host.split("]")[0] + "]"
    return host.lower() in LOCAL_NAMES


def same(given: str, key: str) -> bool:
    return bool(given) and hmac.compare_digest(given.encode(), key.encode())


def key_ok(request: web.Request, key: str) -> bool:
    given = request.cookies.get(COOKIE) or ""
    auth = request.headers.get("Authorization", "")
    if auth.startswith("Bearer "):
        given = auth[7:].strip()
    return same(given, key)


def other_site(request: web.Request) -> bool:
    """Sent by a page of another site, which may not drive or watch a server, even one on this computer."""
    origin = request.headers.get("Origin")
    return bool(origin) and origin.split("://", 1)[-1].lower() != (request.host or "").lower()


def allowed(request: web.Request, key: str, always_key: bool = False) -> bool:
    if not always_key and is_local(request):
        return True
    return key_ok(request, key)
