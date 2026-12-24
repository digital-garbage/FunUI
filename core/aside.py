"""A file of the person's that cannot be read is copied beside itself before anything can write over it."""

from __future__ import annotations

import shutil
from pathlib import Path

from . import log


def keep_copy(path: Path, why, source: str) -> None:
    """The original stays where it is. The same damage is copied and said once; a file damaged again later gets a copy of its own."""
    try:
        data, n = path.read_bytes(), 1
        bad = path.with_name(f"{path.name}.bad")
        while bad.exists():
            if bad.read_bytes() == data:
                return
            n += 1
            bad = path.with_name(f"{path.name}.bad{n}")
        shutil.copy2(path, bad)
        log.alert(source, f"{path.name} could not be read ({why}). A copy was kept as {bad.name}.")
    except OSError:
        pass
