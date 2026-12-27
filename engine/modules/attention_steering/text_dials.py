"""What ratings teach about H3's text dials: how strongly the words act in the first, middle and last third of the blocks.

Each dial learns alone, from the clips' own amounts and the complaints that speak about it. Torch-free: the client draws the amounts,
the server applies them (`attach`) and records what really ran. Amounts set by hand in Text reading come first, and teach too.
"""
import hashlib

import numpy as np

NAMES = ("early", "middle", "late")
ROW, READ = "text_dials_v1", "text_read_v1"
READINGS = ("once", "twice", "imagine", "at_once")     # a clip teaches only runs whose prompt is read the same way

# How far ratings may take each. Less in the early blocks loses the action, less in the middle ones the composition.
RANGES = {"early": (0., .5), "middle": (-.3, .3), "late": (-.5, .3)}
START = (0., 0., -.25)     # the first clip
STEP = .05
ALONE = -.3                # the last blocks go below this only as far as the middle ones go along: down to -0.5 at -0.3

SCALE = .5                 # amounts are counted in halves, so the fit sees numbers of about 1
CURIOSITY = .35            # how much of the doubt a run acts on
MEMORY = 60                # later ratings after which a vote counts half
ENOUGH = 20                # how many clips' worth of votes counts at most, so clips never stop differing a little

# Which complaints speak about a dial. A named fault elsewhere leaves it half approved.
BLAME = {"early": {"motion"}, "middle": {"composition", "quality"}, "late": {"quality"}}
# Complaints that ask for more of the words, and where.
MORE = {("motion", "missing"): ("early",), ("motion", "little"): ("early",), ("adherence", "missing"): NAMES,
        ("adherence", "both"): NAMES, ("adherence", "extra"): ("middle", "late")}


def within(amounts):
    """The amounts inside what ratings may set."""
    early, middle, late = (min(max(x, RANGES[name][0]), RANGES[name][1]) for name, x in zip(NAMES, amounts))
    return [early, middle, max(late, ALONE + 2/3 * min(middle, 0.))]


def vote(row, name):
    """1 liked, -1 disliked for this dial, None when the rating says nothing about it."""
    if row["reward"] > 0:
        return 1.
    faults = dict(row.get("faults") or {})
    if not faults and row.get("axis"):
        faults = {"quality" if row["axis"] == "image" else "composition": "wrong"}
    if not faults or any(name in MORE.get(fault, ()) for fault in faults.items()):
        return -1.
    if set(faults) <= {"variability", "adherence"}:
        return None
    return -1. if set(faults) & BLAME[name] else .5


def shape_of(amount):
    z = np.asarray(amount, dtype=float) / SCALE
    return np.stack((np.ones_like(z), z, -z**2), -1)


def usable(row, reading):
    ran, read = row["rows"].get(ROW), row["rows"].get(READ)
    return (bool(row["reward"]) and getattr(ran, "shape", None) == (3,) and bool(np.isfinite(ran).all())
            and getattr(read, "shape", None) == (1,) and int(read[0]) == READINGS.index(reading))


def choose(rows, cond, reading="once"):
    """-> ([early, middle, late], how many rated clips they rest on)."""
    from ..attention_bandit import learn
    rows = [r for r in rows if usable(r, reading)] if reading in READINGS else []
    if not rows:
        return list(START), 0
    near = [1.] * len(rows) if cond is None else learn.weights_of(rows, cond)[0]
    weights = [a * .5 ** ((len(rows) - 1 - i) / MEMORY) for i, a in enumerate(near)]
    weights = [w * min(1., ENOUGH / sum(weights)) for w in weights]
    # The same ratings always give the same amounts, and the seed of the clip is left alone.
    told = [(r.get("prompt_id"), r["reward"], sorted((r.get("faults") or {}).items())) for r in rows]
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(repr(told).encode()).digest()[:8], "little"))
    chosen = []
    for at, name in enumerate(NAMES):
        sure = np.array([4., 1.5, 1.5])                                       # before any rating the best place is the start
        precision, pull = np.diag(sure), sure * np.array([0., START[at] / SCALE, .5])
        votes = [vote(row, name) for row in rows]
        counted = [(w, v) for w, v in zip(weights, votes) if v is not None]
        # When most clips are liked, a like says "stay", not "further this way": only what beats the usual clip pulls.
        usual = max(0., sum(w * v for w, v in counted) / max(sum(w for w, _ in counted), 1e-6))
        for row, weight, said in zip(rows, weights, votes):
            x = shape_of(np.clip(row["rows"][ROW][at], -1., 1.))
            if said is not None:
                precision += weight * np.outer(x, x)
                pull += weight * (said - usual) * x
            if any(name in MORE.get(fault, ()) for fault in (row.get("faults") or {}).items()):
                up = np.array([0., 1., 0.])                                    # as if clips with more of the words had been liked better
                precision += .25 * weight * np.outer(up, up)
                pull += .25 * weight * up
        cover = np.linalg.inv(precision)
        draw = cover @ pull + CURIOSITY * np.linalg.cholesky(cover) @ rng.standard_normal(3)
        low, high = RANGES[name]
        options = np.linspace(low, high, round((high - low) / STEP) + 1)
        chosen.append(float(options[(shape_of(options) @ draw).argmax()]))
    return [round(x, 3) for x in within(chosen)], len(rows)


def attach(run, learned):
    """Put the learned amounts on the model for this run. -> (the amounts that act, the way the prompt was read, a note), or None for a
    model without these dials."""
    from ..text_reading.server import THIRDS, amount, scale_word_gates, thirds
    net = getattr(getattr(run, "model", None), "denoiser", None)
    blocks = getattr(net, "blocks", None)
    if not blocks or not hasattr(blocks[0], "adaln_proj"):
        return None
    asked = (((getattr(run, "values", None) or {}).get("sampling_manifest") or {}).get("settings") or {}).get("text_reading") or {}
    if not asked.get("enabled"):
        asked = {}
    reading = str(asked.get("reading") or "once")
    by_hand = [amount(asked, name) for name in THIRDS]
    if any(by_hand):                                                          # Text reading applies these itself
        return by_hand, reading, "text dials set by hand"
    if learned is None:
        return [0.] * 3, reading, "text dials not sent"
    if len(learned) != 3 or not all(isinstance(x, (int, float)) and abs(x) <= 1. for x in learned):
        raise ValueError("Invalid text dials")
    for dial, part in zip(learned, thirds(len(blocks))):
        if dial:
            for i in part:
                run.hooks.additions.handles.append(blocks[i].adaln_proj.register_forward_hook(scale_word_gates(1. + dial)))
    return [float(x) for x in learned], reading, "text dials"
