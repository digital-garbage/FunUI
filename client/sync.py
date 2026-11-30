"""The Media bin's two homes: what is on this computer, what is on the server, and the line between them.

Each file's strip says where it is: solid yellow = only here, yellow to blue =
on both, solid blue = only on the server. Sync never blocks Generate: files go
up in the background, and a job waits only for the files its own manifest
names, which jump to the front of the line. The check is by hash, so a renamed
file is not sent twice and a changed file is sent again.
"""

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

from .connection import Connection, ServerError, file_sha256

LOCAL, BOTH, SERVER = "local", "both", "server"


@dataclass
class Entry:
    path: Optional[Path]
    sha256: str
    size: int
    where: str = LOCAL
    sent: int = 0
    error: str = ""

    def to_public(self) -> dict:
        return {"name": self.path.name if self.path else "", "sha256": self.sha256, "size": self.size,
                "where": self.where, "sent": self.sent, "error": self.error}


class MediaSync:
    def __init__(self, folder: Path, state: Path, conn: Connection,
                 on_change: Optional[Callable[[Entry], None]] = None):
        self.folder = Path(folder)
        self.cache_file = Path(state) / "media-hashes.json"
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self.conn = conn
        self.on_change = on_change or (lambda e: None)
        self.entries: Dict[str, Entry] = {}
        self.line: List[str] = []               # shas waiting to go up, front first
        self._lock = threading.Condition()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # --- what is here ---------------------------------------------------------------------------

    def _hashes(self) -> dict:
        try:
            data = json.loads(self.cache_file.read_text())
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def scan(self) -> List[Entry]:
        cache, fresh = self._hashes(), {}
        found: Dict[str, Entry] = {}
        for path in sorted(p for p in self.folder.rglob("*") if p.is_file() and not p.name.startswith(".")):
            st = path.stat()
            stamp = f"{st.st_size}:{st.st_mtime_ns}"
            hit = cache.get(str(path))
            sha = hit["sha256"] if isinstance(hit, dict) and hit.get("stamp") == stamp else file_sha256(path)
            fresh[str(path)] = {"stamp": stamp, "sha256": sha}
            old = self.entries.get(sha)
            found[sha] = Entry(path, sha, st.st_size, old.where if old and old.path else LOCAL)
        tmp = self.cache_file.with_name(self.cache_file.name + ".tmp")
        tmp.write_text(json.dumps(fresh))
        os.replace(tmp, self.cache_file)
        with self._lock:
            for sha, e in self.entries.items():
                if sha not in found and e.where in (SERVER, BOTH):
                    found[sha] = Entry(None, sha, e.size, SERVER)      # deleted here, still there
            self.entries = found
        return list(found.values())

    # --- the line -------------------------------------------------------------------------------

    def check_server(self) -> None:
        """Ask the server, by hash, which files it has (launch and reconnect). Unknown answers change nothing."""
        for e in list(self.entries.values()):
            if e.path is None:
                continue
            try:
                has, sent = self.conn.has(e.sha256)
            except (OSError, ServerError):
                continue
            e.where, e.sent = (BOTH, e.size) if has else (LOCAL, sent)
            self.on_change(e)
        with self._lock:
            self.line = [s for s in self.line if self.entries.get(s) and self.entries[s].where == LOCAL]
            for e in self.entries.values():
                if e.where == LOCAL and e.sha256 not in self.line:
                    self.line.append(e.sha256)
            self._lock.notify_all()

    def first(self, shas: Iterable[str]) -> List[str]:
        """Put a job's own files at the front of the line. Returns those still missing on the server."""
        shas = list(dict.fromkeys(shas))
        with self._lock:
            missing = [s for s in shas if not (self.entries.get(s) and self.entries[s].where == BOTH)]
            unknown = [s for s in missing if s not in self.entries or self.entries[s].path is None]
            if unknown:
                raise KeyError(f"{len(unknown)} file(s) the job needs are not in the Media bin on this computer.")
            self.line = missing + [s for s in self.line if s not in missing]
            self._lock.notify_all()
        return missing

    def start(self) -> None:
        self._thread = threading.Thread(target=self._work, name="funui-sync", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            self._lock.notify_all()
        if self._thread is not None:
            self._thread.join(10)

    def _work(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                while not self.line and not self._stop.is_set():
                    self._lock.wait(1.0)
                if self._stop.is_set():
                    return
                sha = self.line[0]
                entry = self.entries.get(sha)
            if entry is None or entry.path is None or entry.where == BOTH:
                with self._lock:
                    if self.line and self.line[0] == sha:
                        self.line.pop(0)
                continue
            try:
                def progress(done, total, e=entry):
                    e.sent = done
                    self.on_change(e)
                def overtaken(s=sha):
                    # a job's file jumped the line: pause this one between chunks, it resumes later
                    return self._stop.is_set() or (bool(self.line) and self.line[0] != s)
                self.conn.upload(entry.path, sha, progress, should_stop=overtaken)
                ok, _ = self.conn.has(sha)
                if not ok:
                    continue
                entry.where, entry.error = BOTH, ""
            except (OSError, ServerError) as exc:
                entry.error = str(exc)
                self._stop.wait(2.0)                         # the connection is down: wait, then try again
                continue
            self.on_change(entry)
            with self._lock:
                if sha in self.line:
                    self.line.remove(sha)

    def wait_for(self, shas: Iterable[str], timeout: Optional[float] = None) -> bool:
        """For a caller that wants to wait (tests, scripts). Generate itself never waits here."""
        import time
        end = None if timeout is None else time.monotonic() + timeout
        shas = list(shas)
        while True:
            if all(self.entries.get(s) and self.entries[s].where == BOTH for s in shas):
                return True
            if end is not None and time.monotonic() > end:
                return False
            time.sleep(0.05)

    def listing(self) -> List[dict]:
        with self._lock:
            return [e.to_public() for e in self.entries.values()]
