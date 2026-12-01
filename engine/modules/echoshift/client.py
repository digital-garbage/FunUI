"""EchoShift on this computer: the rated clips of the Taste key travel with each run; the run's own clip waits for its rating."""

import base64

import numpy as np

KIND = "echoshift"
KEEP = 32                       # rated clips kept per key (4 x the bank)
MIXED = True                    # clips of different sizes live in one key; a run only uses those of its own size
BANK = 8                        # per side
MAX_SEND = 48 << 20             # bytes of clips one run carries


def _pack(a: np.ndarray) -> dict:
    a = np.ascontiguousarray(a)
    return {"dtype": a.dtype.str, "shape": list(a.shape), "data": base64.b64encode(a.tobytes()).decode("ascii")}


def prepare(run):
    if run.taste is None:
        raise LookupError("off: set a Taste key first, it is what your ratings teach")
    rows = [r for r in run.taste.rows(KIND, blind_to="composition")
            if isinstance(r["rows"].get("latent"), np.ndarray) and r["rows"]["latent"].ndim == 4]
    if not rows:
        run.note("learning: nothing banked yet")
        return {"bank": {"neg": [], "pos": []}}, {}
    shape = rows[-1]["rows"]["latent"].shape               # clips of other sizes cannot be matched against this run
    same = [r for r in rows if r["rows"]["latent"].shape == shape]
    if len(same) < len(rows):
        run.note(f"{len(rows) - len(same)} banked clip(s) left out: made at another size than the latest one")
    bank, used = {"neg": [], "pos": []}, 0
    for side, keep in (("neg", [r for r in same if r["reward"] < 0][-BANK:]), ("pos", [r for r in same if r["reward"] > 0][-BANK:])):
        for r in reversed(keep):
            size = r["rows"]["latent"].nbytes
            if used + size > MAX_SEND:
                break
            used += size
            entry = {"latent": _pack(r["rows"]["latent"].astype(np.float16, copy=False))}
            if isinstance(r["rows"].get("cond"), np.ndarray):
                entry["cond"] = _pack(r["rows"]["cond"].astype(np.float16, copy=False))
            bank[side].append(entry)
    run.note(f"key {run.taste.key!r}{' (frozen)' if run.taste.frozen else ''}: {len(bank['neg'])} disliked, {len(bank['pos'])} liked sent")
    return {"bank": bank}, {}
