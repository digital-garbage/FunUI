"""What rated clips did on their own, turned into the next clip's idea.

Each rated clip left the model's inner state of its first step on a coarse grid of time and place. The part that is the same in
every clip of a prompt belongs to the prompt. What is left is what the model added by itself, and that is all this learns from.

A plan is one draw: with few ratings mostly a new mix of what earlier clips did, with more ratings mostly the way the liked ones
went and away from the disliked ones. The draw never becomes fixed, so clips keep differing.
"""
import numpy as np

GRID = (4, 4, 4)                 # time, height, width
CELLS = GRID[0] * GRID[1] * GRID[2]
PARTS = ("look", "layout", "motion", "words")
FAULT = {"look": "quality", "layout": "composition", "motion": "motion"}
MIN_CLIPS = 4                    # rated clips before there is anything to mix
DOUBT = 1.                       # how noisy a single rating is taken to be
REACH = 1.                       # how far beyond the usual clip a push may go, in spreads of the clips seen


def split(field):
    """[..., CELLS + 1, C] -> the four parts: the whole clip's look, what each place adds, what changes over time, the words."""
    cells = field[..., :CELLS, :].reshape(*field.shape[:-2], *GRID, field.shape[-1])
    time = cells.mean(-4, keepdims=True)
    look = time.mean((-3, -2), keepdims=True)
    return {"look": look, "layout": time - look, "motion": cells - time, "words": field[..., CELLS:, :]}


def vote(row, part):
    """1, -1, or 0 for a rating that says nothing about this part."""
    faults = row.get("faults") or {}
    if faults:
        if set(faults) <= {"variability", "adherence"}:
            return 0
        return -1 if FAULT.get(part) in faults else 0 if part == "words" else 1
    return 1 if row["reward"] > 0 else -1


def draw(x, votes, alike, near, rng):
    """One plan for one part. x [clips, D] states, votes [clips], alike [clips, clips] and near [clips] prompt similarity in 0..1.

    -> (direction with unit size, usual level or None, spread), or None when these clips show no differences."""
    own = alike / alike.sum(1, keepdims=True).clip(1e-6)
    free = x - own @ x                                     # without what belongs to the prompt
    lone = 1 - own.diagonal()                              # a prompt seen once has nothing to compare with
    keep = (lone > .2) & (votes != 0)
    if keep.sum() < 3:
        return None
    free, y, weight = free[keep], votes[keep].astype(float), (.3 + .7 * near[keep])
    size = np.sqrt((free**2).sum(1).mean())
    if not np.isfinite(size) or size < 1e-6:
        return None
    a = free / size * weight[:, None]
    gram = a @ a.T
    y = (y - .5 * np.average(y, weights=weight)) * weight
    n = len(y)
    prior = rng.standard_normal(n) / np.sqrt(n)            # a random mix of differences the model itself has shown
    noisy = y + DOUBT * rng.standard_normal(n) * .5
    mix = np.linalg.solve(gram + DOUBT * np.eye(n), noisy - gram @ prior) + prior
    direction = mix @ a
    length = np.linalg.norm(direction)
    if not np.isfinite(length) or length < 1e-9:
        return None
    direction /= length
    level = x[keep] @ direction
    spread = float((free @ direction).std())
    here = near[keep] > .5
    return direction, float(level[here].mean()) if here.sum() >= 3 else None, spread
