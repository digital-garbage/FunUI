"""Taste guidance on this computer: the rated fingerprints go with the run, the run's own fingerprint waits for its rating."""

from client import learning

KIND = "output_guidance"
NAME = "final"
MIN_SAMPLES = 10


def prepare(run):
    if run.taste is None:
        raise LookupError("off: set a Taste key first, it is what your ratings teach")
    rows = run.taste.rows(KIND)
    liked, disliked = sum(r["reward"] > 0 for r in rows), sum(r["reward"] < 0 for r in rows)
    run.note(f"key {run.taste.key!r}{' (frozen)' if run.taste.frozen else ''}: {liked} liked / {disliked} disliked"
             + ("" if liked + disliked >= MIN_SAMPLES and liked and disliked else f"; steers from {MIN_SAMPLES} rated clips with both kinds"))
    return {"judge": learning.pack_judge_rows(rows, [NAME])}, {}
