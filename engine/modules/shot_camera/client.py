"""Shot camera on this computer: the shortcut texts the run was built from, and the camera's memory, which belongs here
(a backend, a rental especially, is not the place a person's habits are kept): it travels with each run and what the run
learned comes back."""

import json

KIND = "shot_camera"


def memory():
    """The camera's memory module, pointed at this computer's file beside the Taste keys."""
    from client import taste
    from . import memory as mem
    mem.set_path(taste.ROOT.parent / "shot_camera" / "focus_memory.json")
    return mem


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
        held = memory()._read()
    except Exception:                                      # noqa: BLE001 -- a memory that cannot be read is sent as empty: the run still goes
        pass
    return {"pieces": sorted(set(pieces), key=len, reverse=True), "memory": held}, {}


def received(job_id, arrays):
    """What the run changed in the memory it was sent with, made to this computer's memory."""
    got = arrays.get("journal")
    if got is None:
        return
    memory().replay(json.loads(bytes(got.astype("uint8").tobytes()).decode("utf-8")))
