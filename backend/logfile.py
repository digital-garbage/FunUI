"""The backend's own log file: everything it prints (its console and its logging) is also written to `backend.log` in
the FunUI folder, and the run before is kept as `backend.prev.log`. The app's Log page reads it from here, also over SSH."""

import re
import sys
import threading
from pathlib import Path

KEEP_BYTES = 8 * 1024 * 1024
MAX_READ = 512 * 1024
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_KEY = re.compile(r"(\?key=)[A-Za-z0-9_\-.~%]+")          # the access key is a password: the link is printed to the terminal, never kept in the log


class Tee:
    """A stream that also writes what it is given to the log file (flushed per write, so a crash leaves what it said)."""

    def __init__(self, stream, file, lock):
        self.stream, self.file, self.lock = stream, file, lock

    def write(self, text):
        n = self.stream.write(text)
        if isinstance(text, str) and not text.startswith("\r"):         # progress-bar redraws would fill the file
            try:
                with self.lock:
                    self.file.write(_KEY.sub(r"\1<the key, shown only in the terminal>", _ANSI.sub("", text)))
                    self.file.flush()
            except (OSError, ValueError):
                pass
        return n

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def install(root) -> Path:
    """Start writing `backend.log` (the old one becomes `backend.prev.log`) and copy stdout and stderr into it."""
    root = Path(root)
    path = root / "backend.log"
    try:
        root.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size:
            path.replace(root / "backend.prev.log")
        file = open(path, "a", encoding="utf-8", errors="replace")
    except OSError:
        return path                                                      # no log is better than no backend
    lock = threading.Lock()
    sys.stdout, sys.stderr = Tee(sys.stdout, file, lock), Tee(sys.stderr, file, lock)
    return path


def recent(root, limit: int = 600, previous: bool = False) -> dict:
    """{lines, tones, path, detail}: the end of the log (or of the run before)."""
    from core.backend_log import tones
    limit = max(1, min(int(limit or 600), 2000))
    path = Path(root) / ("backend.prev.log" if previous else "backend.log")
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            if size > MAX_READ:
                fh.seek(size - MAX_READ)
                fh.readline()
            text = fh.read().decode("utf-8", errors="replace")
    except OSError:
        why = "There is no log of the run before." if previous else "The backend has written nothing yet."
        return {"lines": [], "tones": [], "path": str(path), "detail": why}
    lines = [ln.rsplit("\r", 1)[-1] for ln in _ANSI.sub("", text).splitlines()][-limit:]
    return {"lines": lines, "tones": tones(lines), "path": str(path), "detail": ""}
