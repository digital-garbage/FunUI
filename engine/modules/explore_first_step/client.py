"""Seed search on this computer: the rated first steps go with the run; the run's own first step waits beside your rating."""

from client import learning

KIND = "first_step"
NAME = "first"


def prepare(run):
    if run.taste is None:
        raise LookupError("off: set a Taste key first, it is what your ratings teach")
    packed = learning.pack_judge_rows(run.taste.rows(KIND), [NAME]).get(NAME)
    n = 0 if packed is None else packed["r"]["shape"][0]
    run.note(f"key {run.taste.key!r}{' (frozen)' if run.taste.frozen else ''}: {n} rated first step(s) sent; searches from 10 with both kinds")
    return {"rows": packed, "frozen": bool(run.taste.frozen)}, {}
