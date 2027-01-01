"""The Media bin's two homes: what is on this computer, what is on the server, and the line between them.

Each file's strip says where it is: solid yellow = only here, yellow to blue =
on both, solid blue = only on the server. Files go up in the background, one after
another. Generate never waits for this line: a run sends the files it uses
itself (client.runs). The check is by hash, so a renamed file is not sent twice
and a changed file is sent again.
"""

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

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
    asked: bool = False                         # whether the server has said if it holds this file: until then nobody knows

    def to_public(self) -> dict:
        return {"name": self.path.name if self.path else "", "sha256": self.sha256, "size": self.size,
                "where": self.where, "sent": self.sent, "error": self.error, "quiet": self.quiet, "asked": self.asked}


class MediaSync:
    def __init__(self, folder: Path, state: Path, conn: Connection,
                 on_change: Optional[Callable[[Entry], None]] = None, keep: Optional[Callable[[Path], bool]] = None,
                 quiet: Optional[Callable[[], set]] = None, listed: Optional[Callable[[], set]] = None):
        self.folder = Path(folder)
        self.keep = keep or (lambda path: True)           # which files of the folder are the bin's (not its index or thumbnails)
        self.quiet = quiet or set                         # -> names of files that do not go up by themselves (a run that uses one sends it)
        self.listed = listed                              # -> the names the bin lists: nothing else in the folder is sent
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
        listed = self.listed() if self.listed else None
        found: Dict[str, Entry] = {}
        for path in self._files():
            if listed is not None and path.name not in listed:
                continue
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
            self.line = [x for x in self.line if x in found and found[x].path is not None and not found[x].quiet]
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
            before = e.where
            try:
                has, sent = self.conn.has(e.sha256)
            except Exception:
                continue
            e.asked = True
            if not has and before == LOCAL and e.where == BOTH:
                continue                                   # it went up while the answer was on its way
            e.where, e.sent = (BOTH, e.size) if has else (LOCAL, sent)
            e.error = ""
            self.on_change(e)
        with self._lock:
            self.line = [s for s in self.line if self.entries.get(s) and self.entries[s].where == LOCAL]
            for e in self.entries.values():
                if e.where == LOCAL and e.path is not None and e.sha256 not in self.line and not e.quiet:
                    self.line.append(e.sha256)
            self._lock.notify_all()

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

                def gone(s=sha):                                 # taken out of the bin while it was going up
                    return self._stop.is_set() or s not in self.line

                self.conn.upload(entry.path, sha, progress, should_stop=gone)
                ok, _ = self.conn.has(sha)
                if not ok:
                    continue
                entry.where, entry.error, entry.asked = BOTH, "", True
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

    def progress(self) -> dict:
        """The line as a whole: {files, bytes, total, name} for what is still going up (nothing when it is empty). `total` is the size of the
        batch since the line was last empty, so a bar can show a share. A file the server was not asked about yet is counted in `checking`,
        not as one that has to go up: after connecting, most of them are there already."""
        with self._lock:
            local = [e for e in self.entries.values() if e.where == LOCAL and not e.quiet and e.path is not None]
            mine, checking = [e for e in local if e.asked or e.error], sum(1 for e in local if not e.asked and not e.error)
            todo = [e for e in mine if e.path is not None and not e.error]
            failed = sum(1 for e in mine if e.error)
            left = sum(max(0, e.size - e.sent) for e in todo)
            if not todo:
                self._batch = 0
            self._batch = max(getattr(self, "_batch", 0), left)
            first = self.entries.get(self.line[0]) if self.line else None
            return {"files": len(todo), "bytes": left, "total": self._batch, "failed": failed, "checking": checking,
                    "name": first.path.name if first is not None and first in todo else ""}

    def listing(self) -> List[dict]:
        with self._lock:
            return [e.to_public() for e in self.entries.values()]
