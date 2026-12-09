"""The client's line to a FunUI server: plain HTTP(S) calls, nothing held open but the event socket.

Works the same over loopback (mode 1), an SSH tunnel (mode 2, the tunnel makes
the server look local) and an address with a key (mode 3, for example a
Cloudflare tunnel). Uploads and downloads go in chunks under the 100 MB a
tunnel accepts and pick up where they stopped.
"""

import hashlib
import http.client
import ipaddress
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Optional, Tuple

CHUNK = 32 * 1024 * 1024
TIMEOUT = 60
RETRIES = 12            # a download that loses its connection asks again (about two minutes in all) before it gives up


class ServerError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Redirects are not followed: the key must never travel to an address it was not given for."""

    def redirect_request(self, *args, **kwargs):
        return None


def is_loopback_url(url: str) -> bool:
    host = urllib.parse.urlsplit(url).hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class Connection:
    def __init__(self, base_url: str, key: Optional[str] = None, chunk: int = CHUNK):
        self.base = base_url.rstrip("/")
        self.key = key
        self.chunk = chunk
        handlers = [_NoRedirect()]
        if is_loopback_url(self.base):
            handlers.append(urllib.request.ProxyHandler({}))     # this machine is never reached through a proxy
        self.opener = urllib.request.build_opener(*handlers)

    def _request(self, method: str, path: str, body: Optional[bytes] = None, headers: Optional[dict] = None,
                 timeout: float = TIMEOUT):
        h = {"Accept": "application/json"}
        if self.key:
            h["Authorization"] = f"Bearer {self.key}"
        h.update(headers or {})
        req = urllib.request.Request(self.base + path, data=body, method=method, headers=h)
        try:
            with self.opener.open(req, timeout=timeout) as resp:
                return resp.status, dict(resp.headers), resp.read()
        except urllib.error.HTTPError as exc:
            try:
                data = exc.read()
            except (OSError, http.client.HTTPException):
                data = b""
            return exc.code, dict(exc.headers or {}), data
        except http.client.HTTPException as exc:          # a connection cut mid-answer is not an OSError
            raise ServerError(0, f"The connection broke during the answer ({type(exc).__name__}).") from None
        except urllib.error.URLError as exc:
            raise ServerError(0, f"The server cannot be reached: {exc.reason}.") from None

    def _json(self, method: str, path: str, payload=None, ok=(200, 201), timeout: float = TIMEOUT):
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        status, _h, data = self._request(method, path, body, {"Content-Type": "application/json"} if body else None, timeout=timeout)
        try:
            parsed = json.loads(data or b"null")
        except ValueError:
            parsed = None
        if status not in ok:
            message = parsed.get("error") if isinstance(parsed, dict) else None
            raise ServerError(status, message or f"The server answered {status}.")
        if parsed is None and data:
            raise ServerError(status, "The server's answer was not readable (a proxy page in the way?).")
        return parsed

    # --- calls ----------------------------------------------------------------------------------

    def health(self) -> dict:
        return self._json("GET", "/api/health")

    def capabilities(self, timeout: float = TIMEOUT) -> dict:
        return self._json("GET", "/api/capabilities", timeout=timeout)

    def submit(self, manifest: dict) -> dict:
        return self._json("POST", "/api/jobs", manifest)

    def job(self, job_id: str) -> dict:
        return self._json("GET", f"/api/jobs/{job_id}")

    def jobs(self) -> dict:
        return self._json("GET", "/api/jobs")

    def cancel(self, job_id: str, soft: bool = False) -> dict:
        return self._json("DELETE", f"/api/jobs/{job_id}" + ("?soft=1" if soft else ""))

    def reorder(self, ids) -> dict:
        return self._json("PATCH", "/api/queue", {"order": list(ids)})

    # --- files ----------------------------------------------------------------------------------

    def has(self, sha: str) -> Tuple[bool, int]:
        """(the server has it, how many bytes of an unfinished upload it holds)."""
        status, headers, _ = self._request("HEAD", f"/api/assets/{sha}")
        if status == 200:
            return True, 0
        if status == 404:
            lowered = {k.lower(): v for k, v in headers.items()}
            return False, int(lowered.get("upload-offset", "0") or 0)
        raise ServerError(status, f"The server answered {status} when asked about a file.")

    def upload(self, path: Path, sha: Optional[str] = None, progress: Optional[Callable[[int, int], None]] = None,
               should_stop: Callable[[], bool] = lambda: False) -> str:
        """Send a file the server lacks, from where the last try stopped. Returns its sha256."""
        path = Path(path)
        sha = sha or file_sha256(path)
        done, offset = self.has(sha)
        size = path.stat().st_size
        if done:
            return sha
        with open(path, "rb") as f:
            while True:
                if should_stop():
                    return sha
                f.seek(offset)
                block = f.read(self.chunk)
                status, _h, data = self._request("PUT", f"/api/assets/{sha}?offset={offset}&size={size}", block,
                                                 {"Content-Type": "application/octet-stream"}, timeout=300)
                try:
                    answer = json.loads(data or b"{}")
                    if not isinstance(answer, dict):
                        raise ValueError
                except ValueError:
                    raise ServerError(status, f"The upload got an unreadable answer ({status}), "
                                              "for example a tunnel error page.") from None
                if status == 409 and "offset" in answer and answer["offset"] != offset and "match" not in answer.get("error", ""):
                    offset = answer["offset"]            # the server has a different amount: continue from there
                    continue
                if status != 200:
                    raise ServerError(status, answer.get("error") or f"The upload failed ({status}).")
                offset = answer["offset"]
                if progress:
                    progress(offset, size)
                if answer["done"]:
                    return sha

    def download(self, sha: str, dest: Path) -> Path:
        """Fetch an asset into `dest` in ranged chunks, resuming a partial file, checked by hash."""
        dest = Path(dest)
        part = dest.with_name(f".{sha[:16]}.part")               # one partial file per asset, never another's
        have = part.stat().st_size if part.exists() else 0
        tries = 0
        while True:
            try:
                status, headers, data = self._request("GET", f"/api/assets/{sha}",
                                                      headers={"Range": f"bytes={have}-{have + self.chunk - 1}"}, timeout=300)
                if status in (502, 503, 504):
                    raise ServerError(status, f"The server answered {status}.")
            except ServerError as exc:
                if exc.status not in (0, 502, 503, 504) or tries >= RETRIES:
                    raise
                tries += 1                                       # a busy or restarting server: what is already here is kept, the rest is asked for again
                time.sleep(min(2.0 * tries, 10.0))
                continue
            tries = 0
            if status == 416:
                if not part.exists():
                    part.touch()                                    # an empty file has no byte range to ask for
                break
            if status not in (200, 206):
                raise ServerError(status, f"The server answered {status} for a result file.")
            mode = "ab" if status == 206 else "wb"
            with open(part, mode) as f:
                f.write(data)
            have = have + len(data) if status == 206 else len(data)
            lowered = {k.lower(): v for k, v in headers.items()}
            total = int(lowered.get("content-range", "/0").rsplit("/", 1)[-1] or 0) if status == 206 else have
            if have >= total or not data:
                break
        if file_sha256(part) != sha:
            part.unlink()
            raise ServerError(0, "A downloaded result did not match its hash and was thrown away.")
        os.replace(part, dest)
        return dest
