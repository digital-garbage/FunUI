"""Shot memory on this computer: which liked shot to reuse, and how much, is drawn from the Taste key when the run is sent."""

import math
import random

import numpy as np

from client import learning, rating_context
from engine.modules.attention_steering.client import automatic_key as automatic_key

REQUIRED_CAPTURE = "coarse"

KIND = "shot_memory"
KEEP = 64
MIXED = True                    # coarse maps of different resolutions live in one key
START_AMOUNT = 0.7
EXPLORE = 0.15
LR = 0.5
AMOUNT_MIN, AMOUNT_MAX = 0.2, 0.95


def _sign(x):
    return (x > 0) - (x < 0)


def shots(rows):
    """The key's rated shots, oldest first, as plain dicts."""
    out = []
    for r in rows:
        p = r["rows"]
        if "coarse" in p and "id" in p:
            out.append({"id": int(p["id"]), "parent": int(p["parent"]), "amount": float(p["amount"]),
                        "reward": float(r["reward"]), "coarse": p["coarse"], "cond": p.get("cond")})
    return out


def learned_amount(rows):
    """How strongly to reuse, replayed from the rated reuses in order: a liked one pulls the value toward the amount it used,
    a disliked one pushes it away."""
    m = START_AMOUNT
    for r in rows:
        if r["parent"] < 0:
            continue
        m += LR * _sign(r["reward"]) * (r["amount"] - m)
        m = min(max(m, AMOUNT_MIN), AMOUNT_MAX)
    return m


def _cosine(a, b):
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    return min(max(float(a @ b) / d, 0.0), 1.0) if d > 1e-12 else 0.0


def choose_parent(rows, cond, channels, rng=random):
    """-> (liked shot to reuse | None, why). Two Thompson draws: reuse-vs-fresh from how reuses and fresh shots have been rated,
    then which liked shot, weighted by how alike its prompt was."""
    by_id = {r["id"] for r in rows}
    reuse_ab, fresh_ab, kids = [1.0, 1.0], [1.0, 1.0], {}
    for r in rows:
        s = _sign(r["reward"])
        if not s:
            continue
        (fresh_ab if r["parent"] < 0 else reuse_ab)[0 if s > 0 else 1] += 1.0
        if r["parent"] in by_id:
            kids.setdefault(r["parent"], [1.0, 1.0])[0 if s > 0 else 1] += 1.0
    liked = [r for r in rows if r["reward"] > 0 and int(r["coarse"].shape[0]) == int(channels)]
    if not liked:
        return None, "fresh: no liked shot yet"
    reuse, fresh_ = rng.betavariate(*reuse_ab), rng.betavariate(*fresh_ab)
    if fresh_ >= reuse:
        return None, f"fresh (reuse {reuse:.2f} < fresh {fresh_:.2f})"
    best, best_theta = None, -1.0
    for r in liked:
        a, b = kids.get(r["id"], [1.0, 1.0])
        theta = rng.betavariate(a + 1.0, b)              # +1: its own like
        stored = r["cond"]
        if cond is not None and stored is not None and np.size(stored) == np.size(cond):
            theta *= _cosine(np.asarray(cond, np.float32).reshape(-1), np.asarray(stored, np.float32).reshape(-1))
        if theta > best_theta:
            best, best_theta = r, theta
    return best, f"reusing a liked shot of {len(liked)} (reuse {reuse:.2f} > fresh {fresh_:.2f})"


def prepare(run):
    if run.taste is None:
        raise LookupError("off: set a Taste key first, it is what your ratings teach")
    manual = run.settings.get("mode") == "manual"
    manual_amount = min(max(float(run.settings.get("amount", START_AMOUNT)), 0.0), AMOUNT_MAX)
    history = run.taste.rows(KIND, blind_to="image")
    if run.prompt or run.cond is not None:
        history = rating_context.matching(history, run.prompt, run.cond)
    # A detailed vote explicitly approves every aspect left on Good.
    rows = shots([dict(r, reward=-1 if "composition" in r["faults"] else 1)
                  if r.get("faults") else r for r in history])
    rng = run.taste.rng()
    channels = int(rows[-1]["coarse"].shape[0]) if rows else 0
    parent, why = choose_parent(rows, run.cond, channels, rng)
    if parent is not None and manual and manual_amount <= 0.0:
        parent, why = None, "fresh (reuse amount is 0)"        # not a reuse: do not record one
    amount = 0.0
    if parent is not None:
        amount = manual_amount if manual else min(max(learned_amount(rows) + rng.gauss(0.0, EXPLORE), AMOUNT_MIN), AMOUNT_MAX)
        why += f", amount {amount:.2f}"
    liked = sum(1 for r in rows if r["reward"] > 0)
    run.note(f"key {run.taste.key!r}: {liked} liked shot(s) of {len(rows)} rated; {why}")
    capture = {"id": np.array(random.getrandbits(62), np.int64), "parent": np.array(parent["id"] if parent else -1, np.int64),
               "amount": np.array(float(amount), np.float32)}
    return {"parent": learning.pack_array(parent["coarse"].astype(np.float16, copy=False)) if parent else None,
            "amount": amount}, capture
