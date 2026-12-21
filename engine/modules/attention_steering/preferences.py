"""Refit small, scene-local steering priors from explicit ratings."""
import base64
import hashlib
from collections import defaultdict

import numpy as np

from . import MAX_RANGE


def blocks(records):
    # Compare independently varied gains against the usual gain. Require
    # repeat observations and shrink sparse estimates toward the local mean.
    samples = [(r["rows"]["blocks_v1"], int(r["reward"] > 0)) for r in records
               if getattr(r["rows"].get("blocks_v1"), "shape", None) == (36,) and r["reward"]]
    if len(samples) < 4:
        return None
    gains, votes = map(np.asarray, zip(*samples))
    seed = hashlib.sha256(gains.tobytes() + votes.tobytes()).digest()
    rng = np.random.default_rng(int.from_bytes(seed[:8], "little"))
    result = []
    for column in gains.T:
        observed = column >= 0
        if observed.sum() < 4:
            result.append(1.)
            continue
        prior = votes[observed].mean()
        scores = {}
        for level in (1., 0., .5, 1.5):
            arm = votes[column == level]
            if level == 1 or len(arm) >= 3:
                scores[level] = (arm.sum() + 6*prior) / (len(arm)+6) + .04*(level == 1)
        gain = max(scores, key=scores.get)
        if rng.random() < .18:
            gain = float(rng.choice([x for x in (0., .5, 1., 1.5) if x != gain]))
        result.append(gain)
    return result if any(result) else None


def recipes(records, proposed=None):
    groups = defaultdict(list)
    for row in records:
        data = row["rows"]
        key, pair = data.get("joint_v1"), data.get("focus")
        if (row["reward"] and getattr(key, "shape", None) == (2,) and key.dtype.kind in "iu"
                and key.any() and getattr(pair, "shape", None) == (2,) and np.all(abs(pair) <= MAX_RANGE)):
            groups[tuple(map(int, key))].append((pair, row["reward"] > 0))
    table = {}
    for key, group in sorted(groups.items(), key=lambda item: -len(item[1]))[:64]:
        pairs, liked = map(np.asarray, zip(*group))
        name = "%d/%d" % key
        if proposed is not None:
            near = np.linalg.norm(pairs-proposed, axis=1) < .016
            if (near & ~liked).sum() >= 2 and not (near & liked).any():
                # Even without a winner, turn away from a repeated local failure.
                # A perpendicular target avoids cancelling both controls.
                p, t = proposed
                table[name] = [-t, p]
                continue
        if liked.sum() < 2:
            continue
        # Prefer repeatable settings well away from rejected combinations.
        candidates = pairs[liked][-32:]
        distance = (candidates[:, None] - pairs) / .025
        support = np.exp(-.5 * (distance**2).sum(2)) @ np.where(liked, 1., -1.5)
        if support.max() >= 1.5:
            table[name] = candidates[support.argmax()].tolist()
    return table


def contrast(examples):
    """Require the direction to separate other examples of both classes."""
    yes, no = [[x for x, label in examples if label == vote] for vote in (True, False)]
    if min(len(yes), len(no)) < 2:
        return None
    a, b = np.stack(yes), np.stack(no)

    def margin(x, other):
        own = (x.sum(0)-x) / (len(x)-1)
        return ((own-other.mean(0))*x).sum(1).mean()

    if min(margin(a, b), margin(b, a)) <= .001:
        return None
    delta = a.mean(0)-b.mean(0)
    return delta / max(np.linalg.norm(delta), 1e-8)


def visual(records, history):
    examples, pairs = [], []
    for row, (pair, votes, _) in zip(records, history):
        x = row["rows"].get("visual_v1")
        if x is None or x.ndim != 1 or not np.isfinite(x).all():
            continue
        if examples and examples[0][0].shape != x.shape:
            continue
        x = x.astype(np.float32)
        examples.append((x / max(np.linalg.norm(x), 1e-8), all(votes[:3])))
        pairs.append(pair)
    direction = contrast(examples)
    if direction is None:
        return {}
    scores = defaultdict(list)
    for pair, (x, _) in zip(pairs, examples):
        scores[pair].append(float(x @ direction))
    return {p: .04 * float(np.mean(v)) for p, v in scores.items()}


def semantics(records):
    words = defaultdict(list)
    for row in records:
        ids, vectors = (row["rows"].get(k) for k in ("words_v1", "contexts_v1"))
        if (getattr(ids, "shape", None) != (4,) or ids.dtype.kind not in "iu" or vectors is None
                or vectors.ndim != 2 or vectors.shape[0] != 4 or vectors.dtype != np.uint8
                or not row["reward"] or set(row.get("faults") or {}) == {"variability"}):
            continue
        for key, vector in zip(ids, vectors):
            if key:
                words[str(int(key))].append((vector, row["reward"] > 0))
    result = {}
    for key, group in sorted(words.items(), key=lambda item: -len(item[1]))[:32]:
        if len(group) < 4 or len({v.size for v, _ in group}) != 1:
            continue
        examples = []
        for v, liked in group:
            x = v.astype(np.float32)-128
            examples.append((x / max(np.linalg.norm(x), 1e-8), liked))
        direction = contrast(examples)
        if direction is not None:
            result[key] = base64.b64encode(direction.astype("<f2").tobytes()).decode()
        if len(result) == 4:
            break
    return result
