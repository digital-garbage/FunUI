"""Which results of a backend have come to this computer whole, by the hash of their content.

The backend keeps every result until it is told to let go of it. When it is updated it gets this list: what is here already
need not take room there any more. A result that never arrived is not on the list, so it stays.
"""

import json
import os
import threading
from pathlib import Path

KEEP = 5000                   # the newest ones; an older one stays on the backend until the person cleans it


class Delivered:
    def __init__(self, path: Path):
        self.path, self._lock = Path(path), threading.Lock()
        try:
            got = json.loads(self.path.read_text(encoding="utf-8"))
            self._shas = dict.fromkeys(s for s in got if isinstance(s, str)) if isinstance(got, list) else {}
        except (OSError, ValueError):
            self._shas = {}

    def add(self, *shas: str) -> None:
        with self._lock:
            new = [s for s in shas if s not in self._shas]
            if not new:
                return
            self._shas.update(dict.fromkeys(new))
            for old in list(self._shas)[:-KEEP]:
                del self._shas[old]
            tmp = self.path.with_name(self.path.name + ".tmp")
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp.write_text(json.dumps(list(self._shas)), encoding="utf-8")
                os.replace(tmp, self.path)
            except OSError:
                pass                                 # not noted on disk: it only stays on the backend longer

    def all(self) -> list:
        with self._lock:
            return list(self._shas)
