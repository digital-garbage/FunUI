"""What ratings teach about LTX's levers. Each lever learns alone, from the clips' amounts per quarter of the blocks.

A straight-line-and-bend fit of the votes, never trusted further than the clips behind it: every run draws from what is still
possible, so amounts nobody has judged keep being tried, and a lever that proves itself settles.
"""
import base64
import hashlib

import numpy as np

from . import GROUPS, LEVERS, LTX_RANGES, MAX_RANGE
from .preferences import contrast

START = (.25, 0., 0., 0., 0.)      # the first clip: a little more of the prompt
REACH, STEP = .5, .1        # how far amounts go at first, and how much further each liked clip near the edge lets them
CURIOSITY = .25            # how much of the doubt a run acts on. More tries too much: in simulation clips got worse than without steering
MEMORY = 60                # later ratings after which a vote counts half

# Which complaints speak about a lever. A named fault elsewhere leaves the lever half approved.
BLAME = {"prompt": {"composition"}, "previous": {"motion", "quality"}, "sound": {"motion"}, "structure": {"quality"}, "sound_prompt": set()}
# A complaint that says which way to go: (lever, direction).
WAY = {("motion", "missing"): ("previous", -1), ("motion", "little"): ("previous", -1),
       ("motion", "excessive"): ("previous", 1), ("quality", "flicker"): ("previous", 1)}


def fits(row):
    """Whether the clip was made with LTX. One from before a lever existed has fewer of them."""
    shape = getattr(row["rows"].get("focus"), "shape", ())
    return len(shape) == 2 and 0 < shape[0] <= len(LEVERS) and shape[1] == GROUPS


def vote(row, lever):
    """1 liked, -1 disliked for this lever, None when the rating says nothing about it."""
    if row["reward"] > 0:
        return 1.
    faults = set(row.get("faults") or {})
    if not faults:
        axis = row.get("axis")
        faults = {"quality" if axis == "image" else "composition"} if axis else set()
        if not faults:
            return -1.
    faults -= {"variability", "adherence"}           # variety changes how much is tried, adherence has a pull of its own
    if not faults:
        return None
    return -1. if faults & BLAME[lever] else .5


def shape_of(groups):
    """What the fit sees of amounts [..., groups], which are at most about 1: any clip at all, the level all blocks share, how far
    each quarter is from it, and how far the whole is from doing nothing."""
    u = np.asarray(groups, dtype=float)
    level = u.mean(-1, keepdims=True)
    return np.concatenate((np.ones_like(level), level, u - level, -(u**2).mean(-1, keepdims=True)), -1)


# How sure the fit is of each of these before any rating, and what it expects: a quarter seldom wants the opposite of the others, and
# until shown otherwise less is safer than more.
SURE = np.r_[4., 1.5, np.full(GROUPS, 8.), 1.]
EXPECTED = np.r_[0., 0., np.zeros(GROUPS), .5]


def lever_amounts(rows, weights, lever, curiosity, rng):
    at = LEVERS.index(lever)
    if not any(LTX_RANGES[lever]):
        return np.zeros(GROUPS)
    precision, pull = np.diag(SURE), SURE * EXPECTED
    low, high = LTX_RANGES[lever]
    reach = REACH
    for row, weight in zip(rows, weights):
        ran = np.asarray(row["rows"]["focus"], dtype=float)
        groups = ran[at] if at < len(ran) else np.zeros(GROUPS)
        if not np.isfinite(groups).all():
            continue
        said = vote(row, lever)
        if said is not None:
            x = shape_of(groups)
            precision += weight * np.outer(x, x)
            pull += weight * said * x
        if said == 1. and abs(groups).max() >= reach - STEP / 2:
            reach = min(max(-low, high), reach + STEP)
        for axis, reason in (row.get("faults") or {}).items():
            target, way = WAY.get((axis, reason), (None, 0))
            if target == lever:                      # as if clips further that way had been liked better
                x = shape_of(np.full(GROUPS, float(way))) - shape_of(np.zeros(GROUPS))
                x[-1] = 0.
                precision += .25 * weight * np.outer(x, x)
                pull += .25 * weight * x
    cover = np.linalg.inv(precision)
    draw = cover @ pull + curiosity * np.linalg.cholesky(cover) @ rng.standard_normal(len(SURE))
    levels = np.linspace(max(low, -reach), min(high, reach), 13)
    options = [np.full(GROUPS, a) for a in levels]
    for group in range(GROUPS):                      # one quarter of the blocks may go its own way
        for a in levels:
            for b in levels[::3]:
                option = np.full(GROUPS, a)
                option[group] = b
                options.append(option)
    options = np.stack(options)
    return options[(shape_of(options) @ draw).argmax()]


def direction(rows):
    """What the picture's half of liked prompts shares and that of disliked ones does not, or None while the ratings do not tell them apart."""
    examples, seen = [], {}
    for row in rows[-200:]:
        x, width = row["rows"].get("cond"), row["rows"].get("picture_width_v1")
        faults = set(row.get("faults") or {})
        if x is None or width is None or not 0 < int(width[0]) <= x.size or faults and faults <= {"variability", "adherence"}:
            continue
        x = np.asarray(x, dtype=np.float32).ravel()[:int(width[0])]
        length = np.linalg.norm(x)
        if np.isfinite(length) and length > 1e-6:
            examples.append((x / length, row["reward"] > 0))
            seen.setdefault(x.tobytes(), set()).add(row["reward"] > 0)
    examples = [e for e in examples if e[0].size == examples[-1][0].size]
    if len(seen) < 4:                                # the same prompt again and again says nothing about prompts
        return None
    return contrast(examples)


def prepare(run, rows, cond, least):
    """The amounts of this run. `least`: the pull to the prompt that clips which missed theirs ask for."""
    from ..attention_bandit import learn
    rows = [r for r in rows if fits(r) and r["reward"]]
    if not rows:
        run.note("no LTX ratings yet, starting with a little more pull to the prompt")
        amounts = np.repeat(np.array(START)[:, None], GROUPS, 1)
    else:
        near = [1.] * len(rows) if cond is None else learn.weights_of(rows, cond)[0]
        weights = [a * .5 ** ((len(rows) - 1 - i) / MEMORY) for i, a in enumerate(near)]
        variety = sum({"repetitive": 1, "inconsistent": -1}.get((r.get("faults") or {}).get("variability"), 0) * .8 ** i
                      for i, r in enumerate(reversed(rows)))
        curiosity = CURIOSITY * (2.5 if variety >= .8 else .4 if variety <= -.8 else 1.)
        # The same ratings always give the same amounts, and the seed of the clip is left alone.
        seed = hashlib.sha256(repr([(r.get("prompt_id"), r["reward"], sorted((r.get("faults") or {}).items())) for r in rows]).encode()).digest()
        rng = np.random.default_rng(int.from_bytes(seed[:8], "little"))
        amounts = np.stack([lever_amounts(rows, weights, lever, curiosity, rng) for lever in LEVERS])
    least = least / MAX_RANGE * LTX_RANGES["prompt"][1]                 # counted in the other model's range
    if least and (amounts[0] < least).any():
        run.note(f"Clips missed what their prompt asked for: pull to the prompt is at least {least:+.4f}")
        amounts[0] = np.maximum(amounts[0], least)
    amounts = amounts.round(4)
    run.note(f"{len(rows)} LTX ratings, " + ", ".join(f"{name} {'/'.join(f'{x:+.3f}' for x in row)}" for name, row in zip(LEVERS, amounts)))
    plan = {"amounts": amounts.tolist()}
    way = direction(rows)
    if way is not None:
        plan["direction"] = base64.b64encode(np.asarray(way, dtype="<f2").tobytes()).decode()
    return plan
