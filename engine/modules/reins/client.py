"""REINS on this computer: the liked-minus-disliked direction of each steered block travels with the run."""

from client import learning
from shared import blocks as B

KIND = "reins"
TOP = 1000      # the model's block count is the server's to know: it ignores blocks past its last


def prepare(run):
    if run.taste is None:
        raise LookupError("off: set a Taste key first, it is what your ratings teach")
    steer, problems = B.parse_blocks(run.settings.get("blocks"), TOP)
    for problem in problems:
        run.note(f"ignored {problem}")
    strength = float(run.settings.get("strength", 0.0))
    dirs, summary = learning.pack_directions(run.taste, KIND, steer, strength)
    run.note(summary)
    return {"dirs": dirs, "steer": steer}, {}
