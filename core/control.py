"""Which feature modules are switched off because they failed a run.

A module that raised during a run is written down here and stays off for later runs until the person turns it back on
(Settings > Models & Pipeline). Loaders and the model's own stations are structure and are never held.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Dict

from . import config, log

_lock = threading.Lock()
_mem: Dict[str, dict] = {}       # what could not be written to disk: still off, for this session


def _file() -> Path:
    return Path(config.QUARANTINE_FILE)


def _read() -> Dict[str, dict]:
    try:
        raw = json.loads(_file().read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not all(isinstance(k, str) and isinstance(v, dict) for k, v in raw.items()):
            raise ValueError("it is not a list of modules")
    except FileNotFoundError:
        raw = {}
    except (OSError, ValueError) as exc:          # a file that exists but cannot be read: set aside and said, so earlier holds are not silently lost
        try:
            os.replace(_file(), _file().with_name(_file().name + ".bad"))
            kept = f"it was kept as {_file().name}.bad and the list starts empty."
        except OSError:
            kept = "it could not be set aside, so the list starts empty."
        log.alert("module control", f"the list of switched-off modules could not be read ({exc}); {kept}")
        raw = {}
    return {**raw, **_mem}


def _write(entries: Dict[str, dict]) -> None:
    path = _file()
    tmp = path.with_suffix(".tmp")
    _mem.clear()
    try:
        if not entries:
            path.unlink(missing_ok=True)
            return
        tmp.write_text(json.dumps(entries, indent=1), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        _mem.update(entries)
        log.warning("module control", f"could not write {path.name}: {exc}. The switched-off list is kept for this session only.")


def hold(module_id: str, reason: str) -> bool:
    """Switch a module off after it failed a run, until the person turns it back on. -> whether it was newly held."""
    with _lock:
        entries = _read()
        if module_id in entries:
            return False
        entries[module_id] = {"reason": str(reason)[:400], "when": time.strftime("%Y-%m-%d %H:%M")}
        _write(entries)
    log.alert("module control", f"{module_id} failed and is now OFF until you turn it back on (Settings > Models & Pipeline): {reason}")
    return True


def held() -> Dict[str, dict]:
    """{module id: {reason, when}} of every module switched off by a failure."""
    with _lock:
        return dict(_read())


def release(module_id: str) -> bool:
    with _lock:
        entries = _read()
        if module_id not in entries:
            return True                          # not held: already on
        del entries[module_id]
        _write(entries)
        return module_id not in _read()          # false when the file could not be changed: the module is still off
