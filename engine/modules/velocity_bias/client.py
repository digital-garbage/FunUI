"""Velocity bias on this computer: the liked clips' motions (of the newest size) travel with the run; only liked clips are banked."""

import numpy as np

from client import learning

KIND = "velocity"
KEEP = 16                       # a banked direction is a whole latent: keep few
ONLY = "liked"                   # a disliked clip would only push the liked ones out under KEEP
MIXED = True                    # clips of different sizes coexist in one key
MAX_SEND = 32 << 20


def prepare(run):
    if run.taste is None:
        raise LookupError("off: set a Taste key first, it is what your ratings teach")
    liked = [r for r in run.taste.rows(KIND) if r["reward"] > 0 and isinstance(r["rows"].get("v"), np.ndarray)]
    out = []
    if liked:
        shape = liked[-1]["rows"]["v"].shape                  # a banked motion only fits clips of its own size
        used = 0
        for r in reversed([r for r in liked if r["rows"]["v"].shape == shape]):
            if used + r["rows"]["v"].nbytes > MAX_SEND:
                break
            used += r["rows"]["v"].nbytes
            entry = {"v": learning.pack_array(r["rows"]["v"].astype(np.float16, copy=False))}
            if isinstance(r["rows"].get("sig"), np.ndarray):
                entry["sig"] = learning.pack_array(r["rows"]["sig"].astype(np.float16, copy=False))
            out.append(entry)
    run.note(f"key {run.taste.key!r}{' (frozen)' if run.taste.frozen else ''}: {len(out)} liked clip(s) sent" if out
             else f"key {run.taste.key!r}: learning, nothing liked banked yet")
    return {"liked": out}, {}
