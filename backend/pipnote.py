"""What pip's output says about an install in progress: the stage, the file it is on, and how fast it is downloading.

pip is run with `--progress-bar raw`, which prints a line "Progress <done> of <total>" (bytes) for every chunk, so a pipe
gets numbers it can use. `PipNote.feed(line, now)` reads one line and returns the fields of the card that changed.
"""
import os
import re
from urllib.parse import unquote, urlparse

_PROGRESS = re.compile(r"^Progress (\d+) of (\d+)$")
_SIZE = re.compile(r"\(([\d.]+ ?[kKMGT]?B)\)")


class PipNote:
    def __init__(self):
        self.file = ""
        self.stage = ""
        self.done = 0
        self.total = 0
        self.speed = 0.0                 # bytes per second, smoothed
        self._at = 0.0
        self._last = 0

    def snapshot(self) -> dict:
        return {"stage": self.stage, "file": self.file, "done": self.done, "total": self.total, "speed": round(self.speed)}

    def feed(self, line: str, now: float) -> bool:
        """True when the snapshot changed."""
        line = line.strip()
        m = _PROGRESS.match(line)
        if m:
            done, total = int(m.group(1)), int(m.group(2))
            if self._at and now > self._at and done >= self._last:
                inst = (done - self._last) / (now - self._at)
                self.speed = inst if not self.speed else 0.8 * self.speed + 0.2 * inst
            self._at, self._last = now, done
            self.done, self.total, self.stage = done, total, "Downloading"
            return True
        if line.startswith("Collecting "):
            self.stage, self.file = "Looking up", line[len("Collecting "):].split(" ", 1)[0]
        elif line.startswith("Downloading "):
            rest = line[len("Downloading "):]
            url = rest.split(" ", 1)[0]
            self.file = os.path.basename(unquote(urlparse(url).path)) or url
            self.stage, self.done, self.total, self.speed, self._at, self._last = "Downloading", 0, 0, 0.0, 0.0, 0
        elif line.startswith("Using cached "):
            self.file = os.path.basename(unquote(urlparse(line.split(" ")[2]).path)) or self.file
            self.stage, self.done, self.total, self.speed = "Using the saved download", 0, 0, 0.0
        elif line.startswith("Installing collected packages"):
            self.stage, self.done, self.total, self.speed = "Installing", 0, 0, 0.0
        elif line.startswith("Successfully installed"):
            self.stage, self.done, self.total, self.speed = "Installed", 0, 0, 0.0
        else:
            return False
        return True
