"""Early taste guidance on this computer: the rated fingerprints of each quarter go with the run."""

from client import learning

KIND = "trajectory_guidance"
QUARTERS = 4
MIN_SAMPLES = 10


def prepare(run):
    if run.taste is None:
        raise LookupError("off: set a Taste key first, it is what your ratings teach")
    rows = run.taste.rows(KIND)
    liked, disliked = sum(r["reward"] > 0 for r in rows), sum(r["reward"] < 0 for r in rows)
    run.note(f"key {run.taste.key!r}{' (frozen)' if run.taste.frozen else ''}: {liked} liked / {disliked} disliked"
             + ("" if liked + disliked >= MIN_SAMPLES and liked and disliked else f"; each quarter steers from {MIN_SAMPLES} rated clips"))
    return {"judge": learning.pack_judge_rows(rows, [f"q{q}" for q in range(QUARTERS)])}, {}
