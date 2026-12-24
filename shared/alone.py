"""One process for one folder: a lock that lasts as long as the process does, however it ends."""

import errno
import os
from pathlib import Path
from typing import Dict

_HELD: Dict[tuple, object] = {}                # what this process holds, with the open lock files


def take(folder: Path, name: str, note: str = "") -> bool:
    """Whether this process is now the only `name` on `folder`. `note` is what others may read about it (see `note`). A folder that cannot
    hold a lock (some network drives) never stands in the way."""
    folder = Path(folder)
    key = (str(folder.resolve()), name)
    if key not in _HELD:
        try:
            folder.mkdir(parents=True, exist_ok=True)
            held = open(folder / f"{name}.lock", "a+")
        except OSError:
            return True
        try:
            if os.name == "nt":
                import msvcrt
                held.seek(0)
                msvcrt.locking(held.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            held.close()
            return exc.errno not in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES, errno.EDEADLK)
        _HELD[key] = held
    if note:
        try:
            (folder / f"{name}.note").write_text(note, encoding="utf-8")
        except OSError:
            pass
    return True


def note(folder: Path, name: str) -> str:
    """What the last process that held `name` on `folder` said about itself, or "". It may have ended since."""
    try:
        return (Path(folder) / f"{name}.note").read_text(encoding="utf-8").strip()
    except OSError:
        return ""
