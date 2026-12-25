"""Movement infusion on this computer: the shortcut texts the run was built from, and the camera's memory, which belongs here
(a backend, a rental especially, is not the place a person's habits are kept): it travels with each run and what the run
learned comes back."""

import contextlib
import json
import logging

log = logging.getLogger(__name__)

KEPT = "shot_camera.json"


def _file(key):
    from client import taste
    return taste._dir(key) / KEPT


@contextlib.contextmanager
def memory(key):
    """The camera's memory module, pointed at what this Taste key holds."""
    from . import memory as mem
    with mem._LOCK:
        mem.set_path(_file(key))
        try:
            yield mem
        finally:
            mem.set_path(None)


def rate(job, *verdict):
    """A clip was rated: the key its run learned under takes the lesson. A frozen key learns nothing."""
    from client import taste
    for key in taste.keys():
        if _file(key).is_file() and not taste.is_frozen(key):
            with memory(key) as mem:
                mem.on_rating(job, *verdict)


def bring_up_to_date():
    """Once when the app starts: what was kept beside the Taste keys moves into the default one."""
    from client import taste
    old, new = taste.ROOT.parent / "shot_camera" / "focus_memory.json", _file(taste.DEFAULT)
    if old.is_file() and not new.exists():
        try:
            new.parent.mkdir(parents=True, exist_ok=True)
            old.replace(new)
        except OSError as exc:
            log.warning("the camera memory could not be moved to the default Taste key: %s", exc)


def prepare(run):
    pieces = []
    try:
        from core import shortcuts
        for sc in shortcuts.listing():
            if sc.enabled:
                pieces.extend(r.strip() for r in sc.replacements if len(r.strip()) >= 15)
    except Exception:                                      # noqa: BLE001 -- no library: nothing is split, times still come
        pass
    held = {}
    try:
        with memory(run.taste.key) as mem:
            held = mem._read()
    except Exception:                                      # noqa: BLE001 -- a memory that cannot be read is sent as empty: the run still goes
        pass
    return {"pieces": sorted(set(pieces), key=len, reverse=True), "memory": held}, {}


def received(job_id, arrays, key=None):
    """What the run changed in the memory it was sent with, made to this computer's memory."""
    got = arrays.get("journal")
    from client import taste
    if got is None or not key or taste.is_frozen(key):
        return
    with memory(key) as mem:
        mem.replay(json.loads(bytes(got.astype("uint8").tobytes()).decode("utf-8")))
