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
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Optional, Tuple

CHUNK = 32 * 1024 * 1024
SMALL_CHUNK = 512 * 1024        # what a very slow line sends in one go: at 300 s a block that is 2 KB a second
TIMEOUT = 60
UPLOAD_RETRIES = 4                          # times a block of an upload is sent again after a cut line
FIRST = 1024 * 1024     # the first piece, which tells the size
STREAMS = 4             # requests at once for one download
DIRECT_STREAMS = 12     # over the direct port: a plain connection is cheap, and on a long route each one is held to a few Mbit/s
DIRECT_FIRST = 256 * 1024     # over the direct port the first piece is asked alone, so it is kept small
RETRIES = 12            # a download that loses its connection asks again (about two minutes in all) before it gives up


class ServerError(RuntimeError):
    def __init__(self, status: int, message: str, lost: bool = False):
        super().__init__(message)
        self.status = status
        self.lost = lost                  # the request went out and no answer came back: it may have been taken


class CorruptDownload(ServerError):
    """The bytes that arrived do not hash to the name they were asked by: asking again once or twice can help, a line that is down it is not."""

    def __init__(self, message: str):
        super().__init__(0, message)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class DownloadStopped(Exception):
    """A download that was asked to stop; the bytes that arrived without a gap stay for a later try."""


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


def _trusting(certificate: str) -> urllib.request.HTTPSHandler:
    """https that trusts this one certificate (PEM) and nothing else."""
    import ssl
    ctx = ssl.create_default_context(cadata=certificate)
    ctx.check_hostname = False                            # the certificate is pinned: the address (an IP) need not be on it
    return urllib.request.HTTPSHandler(context=ctx)


def _certificate_of(base: str, fingerprint: str) -> str:
    """The certificate the server shows (PEM), if it is the one the link names. The key is sent only after this."""
    import ssl
    at = urllib.parse.urlsplit(base)
    pem = ssl.get_server_certificate((at.hostname, at.port or 443), timeout=10)
    if hashlib.sha256(ssl.PEM_cert_to_DER_cert(pem)).hexdigest() != fingerprint.lower():
        raise RuntimeError("The machine at this address is not the one the link was made by: its certificate is another one. If the backend was installed again, use the link it prints now.")
    return pem


class Connection:
    def __init__(self, base_url: str, key: Optional[str] = None, chunk: int = CHUNK, fingerprint: str = ""):
        """`fingerprint`: the sha256 of the one certificate this server is trusted by (its link carries it). Without one, the usual authorities decide."""
        self.base = base_url.rstrip("/")
        self.key = key
        self.chunk = self.block = chunk                          # `block`: what an upload sends in one go now; smaller on a line too slow for a whole chunk
        self._download_turn = threading.Lock()
        handlers = [_NoRedirect()]
        if fingerprint:
            handlers.append(_trusting(_certificate_of(self.base, fingerprint)))
        if is_loopback_url(self.base):
            handlers.append(urllib.request.ProxyHandler({}))     # this machine is never reached through a proxy
        self.opener = urllib.request.build_opener(*handlers)
        self._tl = threading.local()
        self.lanes = []                                          # (base url, alive()) of the direct doors to the same server, for files
        self.lane_keys = {}
        self.lane_openers = {}                                   # an https door's opener, which trusts only that door's certificate

    def add_lane(self, base: str, alive=lambda: True, key: Optional[str] = None, certificate: Optional[str] = None) -> None:
        """Another route to the same server for download pieces; `key` when that route asks for one (the direct door).
        `certificate` (PEM) is the one certificate an https route is trusted by: nothing else is accepted on it."""
        base = base.rstrip("/")
        self.lanes.append((base, alive))
        if key:
            self.lane_keys[base] = key
        if certificate:
            self.lane_openers[base] = urllib.request.build_opener(_NoRedirect(), _trusting(certificate))

    LANE_REST = 60.0                                   # seconds a lane that just failed a piece is left alone

    def _rested(self, base: str) -> bool:
        return time.monotonic() - self.__dict__.setdefault("_lane_bad", {}).get(base, -1e9) > self.LANE_REST

    def _door(self) -> Optional[str]:
        """The direct door for files, when there is a live one that has not just failed."""
        return next((b for b, ok in list(self.lanes) if b in self.lane_keys and ok() and self._rested(b)), None)

    def _request(self, method: str, path: str, body: Optional[bytes] = None, headers: Optional[dict] = None,
                 timeout: float = TIMEOUT, base: Optional[str] = None):
        h = {"Accept": "application/json"}
        key = self.lane_keys.get(base) if base else self.key
        if key:
            h["Authorization"] = f"Bearer {key}"
        h.update(headers or {})
        req = urllib.request.Request((base or self.base) + path, data=body, method=method, headers=h)
        began = time.perf_counter()
        try:
            with (self.lane_openers.get(base) or self.opener).open(req, timeout=timeout) as resp:
                self._tl.wait = time.perf_counter() - began
                return resp.status, dict(resp.headers), resp.read()
        except urllib.error.HTTPError as exc:
            try:
                data = exc.read()
            except (OSError, http.client.HTTPException):
                data = b""
            return exc.code, dict(exc.headers or {}), data
        except http.client.HTTPException as exc:          # a connection cut mid-answer is not an OSError
            raise ServerError(0, f"The connection broke during the answer ({type(exc).__name__}).", lost=True) from None
        except urllib.error.URLError as exc:
            gone = ServerError(0, f"The server cannot be reached: {exc.reason}.")
            gone.refused = isinstance(exc.reason, ConnectionRefusedError)          # the machine answers, and nothing listens on that port
            raise gone from None
        except OSError as exc:                            # a read that timed out or a socket that broke is not a URLError
            raise ServerError(0, f"The server did not answer in time ({type(exc).__name__}).", lost=True) from None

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
        """The same request always makes the same job, so one whose answer was lost is asked again rather than left running unseen."""
        lost = False
        for wait in (1.0, 3.0, None):
            try:
                return self._json("POST", "/api/jobs", manifest)
            except ServerError as exc:
                lost = lost or exc.lost
                exc.lost = lost
                if exc.status or wait is None:
                    raise
            time.sleep(wait)

    def job(self, job_id: str) -> dict:
        return self._json("GET", f"/api/jobs/{job_id}")

    def cancel(self, job_id: str, soft: bool = False) -> dict:
        return self._json("DELETE", f"/api/jobs/{job_id}" + ("?soft=1" if soft else ""))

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
        failed = 0                                       # tries in a row that got no answer
        with open(path, "rb") as f:
            while True:
                if should_stop():
                    return sha
                f.seek(offset)
                block, began = f.read(min(self.block, self.chunk)), time.monotonic()
                put = lambda **over: self._request("PUT", f"/api/assets/{sha}?offset={offset}&size={size}", block,       # noqa: E731, B023
                                                   {"Content-Type": "application/octet-stream"}, timeout=300, **over)
                door = self._door()
                try:
                    try:
                        status, _h, data = put(**({"base": door} if door else {}))
                    except ServerError as exc:
                        if not door or exc.status != 0:
                            raise
                        self.__dict__.setdefault("_lane_bad", {})[door] = time.monotonic()     # or every block after this one waits on it again
                        status, _h, data = put()         # the door did not answer: SSH
                except ServerError as exc:
                    failed += 1
                    if exc.status != 0 or failed > UPLOAD_RETRIES:
                        raise
                    self.block = max(min(SMALL_CHUNK, self.chunk), self.block // 4)           # a block that was not whole in time is lost: less of it next time
                    time.sleep(0.5 * 2 ** (failed - 1))  # a cut line: the same block again, and the server says how much it really holds
                    continue
                failed = 0
                if time.monotonic() - began < 10:
                    self.block = min(self.chunk, self.block * 2)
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

    def _piece(self, sha: str, start: int, end: int, should_stop: Optional[Callable[[], bool]] = None):
        """One byte range of an asset, asked again while the server is busy or the line breaks. -> (status, headers, data)"""
        tries = 0
        while True:
            lane = None
            try:
                self._tl.wait = None
                began = time.perf_counter()
                lane = self._door() if tries == 0 else None       # a piece asked again goes over the main route
                status, headers, data = self._request("GET", f"/api/assets/{sha}", headers={"Range": f"bytes={start}-{end}"}, timeout=300,
                                                      **({"base": lane} if lane else {}))
                took = time.perf_counter() - began
                wait = self._tl.wait if self._tl.wait is not None else 0.0
                with self._lock:
                    self._pieces.append((wait, took - wait, len(data)))
                    self._routes.add(lane or "")
                if status in (502, 503, 504):
                    raise ServerError(status, f"The server answered {status}.")
                if lane and status not in (200, 206):                # the direct door answers wrongly (another key, another service): the main route takes over
                    raise ServerError(0, f"The direct door answered {status}.")
                return status, headers, data
            except OSError as exc:                                   # a connection reset while the body was read
                if lane:
                    self.__dict__.setdefault("_lane_bad", {})[lane] = time.monotonic()
                exc = ServerError(0, f"The connection broke during the answer ({type(exc).__name__}).", lost=True)
                if tries >= RETRIES:
                    raise exc from None
                tries += 1
                self._pause(tries, should_stop)
            except ServerError as exc:
                if lane and exc.status in (0, 502, 503, 504):
                    self.__dict__.setdefault("_lane_bad", {})[lane] = time.monotonic()
                if exc.status not in (0, 502, 503, 504) or tries >= RETRIES:
                    raise
                tries += 1                                       # a busy or restarting server: what is already here is kept, the rest is asked for again
                self._pause(tries, should_stop)

    @staticmethod
    def _pause(tries: int, should_stop) -> None:
        """The wait before asking again, in short steps so Stop is heard during it."""
        end = time.monotonic() + min(2.0 * tries, 10.0)
        while time.monotonic() < end:
            if should_stop and should_stop():
                raise DownloadStopped()
            time.sleep(0.1)

    def download(self, sha: str, dest: Path, should_stop: Optional[Callable[[], bool]] = None) -> Path:
        """One download at a time on a connection: its pieces, routes and stop test are kept on the connection, so a second one
        waits for the first instead of replacing them. Fetch an asset into `dest` in ranged chunks, resuming a partial file, checked by hash. After the first chunk (which tells the
        size) the rest comes over STREAMS requests at once: one stream through an SSH tunnel or across the world is held back by its own
        window and round trip, several fill the line. `last_download` says how long it took. `should_stop()` true: DownloadStopped
        between pieces (what arrived stays for a later try)."""
        with self._download_turn:
            return self._download(sha, dest, should_stop)

    def _download(self, sha: str, dest: Path, should_stop, fresh: bool = False) -> Path:
        began = time.perf_counter()
        self._lock, self._pieces, self._routes = threading.Lock(), [], set()
        dest = Path(dest)
        self._should_stop = should_stop or (lambda: False)
        if self._should_stop():
            raise DownloadStopped()
        part = dest.with_name(f".{sha[:16]}.part")               # one partial file per asset, never another's
        have = part.stat().st_size if part.exists() and not fresh else 0
        resumed = have > 0
        status, headers, data = self._piece(sha, have, have + min(self.chunk, DIRECT_FIRST if self._door() else FIRST) - 1, should_stop)      # small: it is asked for alone, to learn the size
        if status == 416:
            if not part.exists():
                part.touch()                                    # an empty file has no byte range to ask for
        elif status not in (200, 206):
            raise ServerError(status, f"The server answered {status} for a result file.")
        else:
            with open(part, "ab" if status == 206 else "wb") as f:
                f.write(data)
            have = have + len(data) if status == 206 else len(data)
            lowered = {k.lower(): v for k, v in headers.items()}
            total = int(lowered.get("content-range", "/0").rsplit("/", 1)[-1] or 0) if status == 206 else have
            if have < total and data:
                self._rest(sha, part, have, total)
        if file_sha256(part) != sha:
            part.unlink()
            if resumed:                                          # a partial file from an interrupted try can have a gap in it: ask for the whole file once
                return self._download(sha, dest, should_stop, fresh=True)
            raise CorruptDownload("A downloaded result did not match its hash and was thrown away.")
        size = part.stat().st_size
        os.replace(part, dest)
        took = time.perf_counter() - began
        pieces = list(self._pieces)
        waits = [p[0] for p in pieces]
        reading = sum(p[1] for p in pieces)
        self.last_download = {"bytes": size, "seconds": took, "pieces": len(pieces), "wait_max": max(waits, default=0.0),
                              "wait_avg": sum(waits) / len(waits) if waits else 0.0,
                              "read_rate": (sum(p[2] for p in pieces) / reading) if reading > 0 else 0.0,
                              "routes": sorted(r.split("//", 1)[-1] if r in self.lane_keys else ("the main connection" if not r else "an extra tunnel")
                                               for r in self._routes)}
        return dest

    def _rest(self, sha: str, part: Path, have: int, total: int) -> None:
        """The bytes from `have` to `total`, several ranges at once, each written at its place. If one fails for good, the file is cut
        back to what arrived without a gap, so the next try resumes from there."""
        from concurrent.futures import ThreadPoolExecutor
        streams = DIRECT_STREAMS if self._door() else STREAMS
        size = max(1, min(self.chunk, -(-(total - have) // streams)))
        ranges = [(a, min(total, a + size) - 1) for a in range(have, total, size)]
        done = {}
        with open(part, "r+b") as f:
            f.truncate(total)

            def one(r):
                if self._should_stop():
                    raise DownloadStopped()
                status, _h, data = self._piece(sha, r[0], r[1], self._should_stop)
                if status != 206 or len(data) != r[1] - r[0] + 1:
                    raise ServerError(status, f"The server answered {status} for a piece of a result file.")
                with open(part, "r+b") as g:              # a handle of its own: a shared position would mix the pieces
                    g.seek(r[0])
                    g.write(data)
                done[r[0]] = r[1] + 1

            failed = None
            with ThreadPoolExecutor(max_workers=streams) as pool:
                for fut in [pool.submit(one, r) for r in ranges]:
                    try:
                        fut.result()
                    except (ServerError, OSError, DownloadStopped) as exc:
                        failed = failed or exc
            if failed is not None:
                upto = have
                while upto in done:
                    upto = done[upto]
                f.truncate(upto)
                raise failed
