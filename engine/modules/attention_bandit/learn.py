"""The explorer's learning, run on this computer when a job is sent: rated rows in, this run's changes out.

Ported from v5 (modules/sampling/attention_bandit), numpy instead of torch. No torch here: the client
imports it. Rows are the Taste key's rated rows of kind KIND: {"reward", "rows": {name: array}}.
"""

import math
import random

import numpy as np

KIND = "attention_bandit"
GROUPS = 4
ARMS = (-1.0, 0.0, 1.0)     # each arm is a factor 1 + size * ARMS[i]: lower, as is, higher
STAY = 1                    # index of "as is"
MODES = 8                   # fixed layout pushes; arm 0 is "no push"
LAYOUT_HEAD_START = 4.0
STAY_HEAD_START = 2.0       # extra likes "as is" starts with, so a new key is stable
NEW_HEAD_START = 4.0        # the same for prompt focus and clip regions
PROMPT_SCALE = 0.3          # a factor on the prompt's keys at the full size wrecked a trained key
START_SPREAD = 0.2
SPREAD_MIN, SPREAD_MAX = 0.05, 0.5
LEARN_MAX = 0.35            # what ratings can grow the size to
LR = 0.5
EXPLORE = 0.05
SHARP = 100.0               # similarity = exp(SHARP * (cos - 1)); cos 0.99 -> 0.37
FLOOR = 0.1                 # what a different prompt's rating still counts for
UNKNOWN = 0.5               # a rating stored without its prompt
SAME = 0.5                  # similarity from which a run counts as this prompt
RECIPE_BAR = 0.65
REGIONS = ("start of the clip", "second quarter", "third quarter", "end of the clip", "sound")
BANDS = 4
RECIPE_EXPLORE = 0.25


def parse_list(spec, top=None):
    """"40" | "38-42" | "10,40,44" -> (sorted numbers, [problems]). `top` caps the range when known."""
    out, problems = set(), []
    for part in str(spec or "").replace(" ", "").split(","):
        if not part:
            continue
        try:
            if "-" in part[1:]:
                a, b = part.split("-", 1)
                lo, hi = sorted((int(a), int(b)))
            else:
                lo = hi = int(part)
        except ValueError:
            problems.append(f"{part!r} is not a number or range")
            continue
        lo2, hi2 = max(lo, 0), hi if top is None else min(hi, top - 1)
        if lo < 0 or (top is not None and hi >= top):
            problems.append(f"{part!r} reaches out of range")
        if hi2 - lo2 > 100000:
            problems.append(f"{part!r} is too long a range")
            hi2 = lo2 + 100000
        out |= set(range(lo2, hi2 + 1))
    return sorted(out), problems


def split(blocks, groups=GROUPS):
    """Sorted block indices -> up to `groups` lists, by depth, sizes differing by at most one."""
    n = min(groups, len(blocks))
    size, extra = divmod(len(blocks), n)
    out, at = [], 0
    for i in range(n):
        step = size + (1 if i < extra else 0)
        out.append(list(blocks[at:at + step]))
        at += step
    return out


def similarity(cond, stored):
    """1 = the same prompt, toward 0 = a different one; None when either is unknown."""
    if cond is None or stored is None or np.size(stored) != np.size(cond):
        return None
    a, b = np.asarray(cond, np.float64).ravel(), np.asarray(stored, np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    cos = float(a @ b / max(na * nb, 1e-8))
    return math.exp(SHARP * (min(cos, 1.0) - 1.0))


def weights_of(rows, cond):
    sims = [similarity(cond, r["rows"].get("cond")) for r in rows]
    return [UNKNOWN if s is None else FLOOR + (1.0 - FLOOR) * s for s in sims], sims


def _ints(a):
    return [int(x) for x in np.asarray(a).ravel().tolist()]


def _same_signature(p, signature):
    return "sig" in p and _ints(p["sig"]) == signature


def counts(rows, signature, n_groups, field="arms", weights=None, n_arms=len(ARMS)):
    """[group][arm] -> [likes, dislikes] over the rated runs made with this block layout."""
    table = [[[0.0, 0.0] for _ in range(n_arms)] for _ in range(n_groups)]
    for i, r in enumerate(rows):
        p = r["rows"]
        if field not in p or r["reward"] == 0 or not _same_signature(p, signature):
            continue
        w = 1.0 if weights is None else weights[i]
        for g, arm in enumerate(_ints(p[field])):
            if g < n_groups and 0 <= arm < n_arms:
                table[g][arm][0 if r["reward"] > 0 else 1] += w
    return table


def learned_spread(rows, signature):
    """The size of a change, replayed from the rated runs in order."""
    m = START_SPREAD
    for r in rows:
        p = r["rows"]
        if "spread" not in p or "arms" not in p or not r["reward"] or not _same_signature(p, signature):
            continue
        if all(a == STAY for f in ("arms", "tarms", "rarms") if f in p for a in _ints(p[f])):
            continue                                  # nothing changed, so nothing to blame on the size
        used = float(np.asarray(p["spread"]).ravel()[0])
        # A dislike can only say "too much": it pushes the size down from a bigger one, never up from a smaller one.
        m += LR * (used - m) if r["reward"] > 0 else LR * min(0.0, m - used)
        m = min(max(m, SPREAD_MIN), LEARN_MAX)
    return m


def tally(rows):
    liked = sum(1 for r in rows if r["reward"] > 0)
    disliked = sum(1 for r in rows if r["reward"] < 0)
    return f"{len(rows)} rated runs ({liked} liked, {disliked} disliked)"


def ranges(blocks):
    out, start = [], None
    for i, b in enumerate(blocks):
        if start is None:
            start = b
        if i + 1 == len(blocks) or blocks[i + 1] != b + 1:
            out.append(str(start) if start == b else f"{start}-{b}")
            start = None
    return ",".join(out)


def describe(groups, picks, spread, words=("sharper", "looser"), what="", blocks=True):
    moved = {}
    for g, a in zip(groups, picks):
        if a != STAY:
            moved.setdefault(a, []).extend(g)
    parts = [f"{what}{words[0] if ARMS[a] < 0 else words[1]} {1.0 + spread * ARMS[a]:g}x "
             + (f"at blocks {ranges(sorted(bs))}" if blocks else f"in {', '.join(bs)}")
             for a, bs in sorted(moved.items())]
    return "; ".join(parts)


def draw(table, rng=random, head=STAY_HEAD_START, stay=STAY):
    """One arm per group: the arm whose Beta draw (likes + 1, dislikes + 1) is highest."""
    picks = []
    for group in table:
        best, best_theta = stay, -1.0
        for arm, (liked, disliked) in enumerate(group):
            theta = rng.betavariate(liked + (head if arm == stay else 0.0) + 1.0, disliked + 1.0)
            if theta > best_theta:
                best, best_theta = arm, theta
        picks.append(best)
    return picks


def pick_recipe(rows, sims, signature, focus, regions=False, rng=random):
    """The arms of a combination liked on THIS prompt, or None."""
    combos = {}
    for r, s in zip(rows, sims):
        p = r["rows"]
        if s is None or s < SAME or not r["reward"] or "arms" not in p or "spread" not in p \
                or not _same_signature(p, signature) or (focus and "tarms" not in p) \
                or (regions and "rarms" not in p):
            continue
        key = (tuple(_ints(p["arms"])), tuple(_ints(p["tarms"])) if focus else None,
               tuple(_ints(p["rarms"])) if regions else None)
        c = combos.setdefault(key, [0, 0, START_SPREAD])
        c[0 if r["reward"] > 0 else 1] += 1
        if r["reward"] > 0:
            c[2] = float(np.asarray(p["spread"]).ravel()[0])
    best, best_theta = None, -1.0
    for key, (liked, disliked, spread) in combos.items():
        if not liked:
            continue
        theta = rng.betavariate(1.0 + liked, 1.0 + disliked)
        if theta > best_theta:
            best, best_theta = (key, spread, liked, disliked), theta
    return best if best_theta > RECIPE_BAR else None


def make_plan(rows, cond, signature, n_groups, focus, manual_spread=None, regions=False, rng=random):
    """What this run does: {arms, tarms | None, rarms | None, spread, recipe | None, same, unknown}."""
    weights, sims = weights_of(rows, cond)
    arms = draw(counts(rows, signature, n_groups, "arms", weights), rng)
    tarms = draw(counts(rows, signature, n_groups, "tarms", weights), rng, head=NEW_HEAD_START) if focus else None
    rarms = draw(counts(rows, signature, len(REGIONS), "rarms", weights), rng, head=NEW_HEAD_START) if regions else None
    spread = learned_spread(rows, signature)
    recipe = pick_recipe(rows, sims, signature, focus, regions, rng)
    if recipe is not None:
        (r_arms, r_tarms, r_rarms), spread, liked, disliked = recipe
        for mine, theirs in ((arms, r_arms), (tarms, r_tarms), (rarms, r_rarms)):
            for i in range(len(mine or ())):
                if rng.random() >= RECIPE_EXPLORE:
                    mine[i] = theirs[i]
        recipe = (liked, disliked)
    spread = manual_spread if manual_spread is not None else min(max(
        spread + rng.gauss(0.0, EXPLORE), SPREAD_MIN), LEARN_MAX)
    return {"arms": arms, "tarms": tarms, "rarms": rarms, "spread": spread, "recipe": recipe,
            "same": sum(1 for s in sims if s is not None and s >= SAME),
            "unknown": sum(1 for s in sims if s is None)}
