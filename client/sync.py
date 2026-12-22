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
    quiet: bool = False

    def to_public(self) -> dict:
        return {"name": self.path.name if self.path else "", "sha256": self.sha256, "size": self.size,
                "where": self.where, "sent": self.sent, "error": self.error, "quiet": self.quiet}


class MediaSync:
    def __init__(self, folder: Path, state: Path, conn: Connection,
                 on_change: Optional[Callable[[Entry], None]] = None, keep: Optional[Callable[[Path], bool]] = None,
                 quiet: Optional[Callable[[], set]] = None):
        self.folder = Path(folder)
        self.keep = keep or (lambda path: True)           # which files of the folder are the bin's (not its index or thumbnails)
        self.quiet = quiet or set                         # -> names of files that go up only when a job asks for them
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

    def _files(self):
        """Media bin files: hidden files and folders are skipped, and so is a link pointing outside the bin."""
        root = self.folder.resolve()
        for dirpath, dirs, names in os.walk(self.folder):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for name in sorted(names):
                if name.startswith(".") or name.endswith(".part"):
                    continue
                path = Path(dirpath) / name
                try:
                    real = path.resolve()
                    if root not in real.parents:
                        continue
                    if path.is_file() and self.keep(path):
                        yield path
                except OSError:
                    continue

    def scan(self) -> List[Entry]:
        """Look at the folder again. Known files keep their state; new ones join the upload line."""
        cache, fresh, quiet = self._hashes(), {}, self.quiet()
        found: Dict[str, Entry] = {}
        for path in self._files():
            try:
                st = path.stat()
                stamp = f"{st.st_size}:{st.st_mtime_ns}"
                hit = cache.get(str(path))
                sha = hit["sha256"] if isinstance(hit, dict) and hit.get("stamp") == stamp else file_sha256(path)
            except OSError:
                continue                                   # vanished or unreadable: left out this time
            fresh[str(path)] = {"stamp": stamp, "sha256": sha}
            if sha in found:
                found[sha].quiet = found[sha].quiet and path.name in quiet          # the same file twice: it goes up when either would
                continue
            with self._lock:
                old = self.entries.get(sha)
            if old is not None:
                old.path, old.size = path, st.st_size
                if old.where == SERVER:
                    old.where = BOTH                       # it was only there; now it is here too
                found[sha] = old
            else:
                found[sha] = Entry(path, sha, st.st_size, LOCAL)
            found[sha].quiet = path.name in quiet
        try:
            tmp = self.cache_file.with_name(self.cache_file.name + ".tmp")
            tmp.write_text(json.dumps(fresh))
            os.replace(tmp, self.cache_file)
        except OSError:
            pass
        with self._lock:
            for sha, e in self.entries.items():
                if sha not in found and e.where in (SERVER, BOTH):
                    e.path, e.where = None, SERVER         # deleted here, still there
                    found[sha] = e
            self.entries = found
            for e in found.values():
                if e.where == LOCAL and e.path is not None and e.sha256 not in self.line and not e.error and not e.quiet:
                    self.line.append(e.sha256)
            self.line = [x for x in self.line if x in found and found[x].path is not None]
            self._lock.notify_all()
        return list(found.values())

    # --- the line -------------------------------------------------------------------------------

    def check_server(self) -> None:
        """Ask the server, by hash, which files it has (launch and reconnect). Unknown answers change nothing."""
        with self._lock:
            entries = list(self.entries.values())
        for e in entries:
            if e.path is None:
                continue
            try:
                has, sent = self.conn.has(e.sha256)
            except Exception:
                continue
            e.where, e.sent = (BOTH, e.size) if has else (LOCAL, sent)
            e.error = ""
            self.on_change(e)
        with self._lock:
            self.line = [s for s in self.line if self.entries.get(s) and self.entries[s].where == LOCAL]
            for e in self.entries.values():
                if e.where == LOCAL and e.path is not None and e.sha256 not in self.line and not e.quiet:
                    self.line.append(e.sha256)
            self._lock.notify_all()

    def first(self, shas: Iterable[str]) -> List[str]:
        """Put a job's own files at the front of the line. Returns those still missing on the server.

        A file only on the server is fine (the job can use it); only a file that is in neither place refuses."""
        shas = list(dict.fromkeys(shas))
        with self._lock:
            missing = [s for s in shas if not (self.entries.get(s) and self.entries[s].where in (BOTH, SERVER))]
            unknown = [s for s in missing if s not in self.entries or self.entries[s].path is None]
            if unknown:
                raise KeyError(f"{len(unknown)} file(s) the job needs are not in the Media bin on this computer.")
            for s in missing:
                self.entries[s].error = ""                 # a job asking for it gives it a fresh try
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
        failures = 0
        while not self._stop.is_set():
            with self._lock:
                while not self.line and not self._stop.is_set():
                    self._lock.wait(1.0)
                if self._stop.is_set():
                    return
                sha = self.line[0]
                entry = self.entries.get(sha)
            if entry is None or entry.path is None or entry.where != LOCAL:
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
                failures = 0
            except Exception as exc:                     # never let one file or one bad answer stop the line
                entry.error = str(exc) or type(exc).__name__
                self.on_change(entry)
                with self._lock:
                    if sha in self.line:
                        self.line.remove(sha)
                    if not isinstance(exc, OSError) or entry.path is not None and entry.path.exists():
                        self.line.append(sha)            # try again later, behind the others
                    else:
                        entry.path = None                # the file is gone from this computer
                failures += 1
                self._stop.wait(min(30.0, 0.5 * 2 ** min(failures, 6)))   # back off while the line keeps failing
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

    def progress(self) -> dict:
        """The line as a whole: {files, bytes, total, name} for what is still going up (nothing when it is empty). `total` is the size of the
        batch since the line was last empty, so a bar can show a share."""
        with self._lock:
            line = set(self.line)
            mine = [e for e in self.entries.values() if e.where == LOCAL and (not e.quiet or e.sha256 in line)]
            todo = [e for e in mine if e.path is not None and not e.error]
            failed = sum(1 for e in mine if e.error)
            left = sum(max(0, e.size - e.sent) for e in todo)
            if not todo:
                self._batch = 0
            self._batch = max(getattr(self, "_batch", 0), left)
            first = self.entries.get(self.line[0]) if self.line else None
            return {"files": len(todo), "bytes": left, "total": self._batch, "failed": failed,
                    "name": first.path.name if first is not None and first.path is not None and first.where == LOCAL else ""}

    def listing(self) -> List[dict]:
        with self._lock:
            return [e.to_public() for e in self.entries.values()]
