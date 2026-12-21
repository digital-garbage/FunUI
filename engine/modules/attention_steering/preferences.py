"""Refit small, scene-local steering priors from explicit ratings."""
import base64
import hashlib
from collections import defaultdict

import numpy as np

from . import MAX_RANGE, vocabulary


def content_vote(row):
    """Adherence and variety have their own controls. Do not blame the
    executed recipe, block gains or timing for those complaints alone."""
    faults = row.get("faults")
    if faults and set(faults) <= {"variability", "adherence"}:
        return 0
    return row["reward"]


def blocks(records):
    # Compare independently varied gains against the usual gain. Require
    # repeat observations and shrink sparse estimates toward the local mean.
    samples = [(r["rows"]["blocks_v1"], int(r["reward"] > 0)) for r in records
               if getattr(r["rows"].get("blocks_v1"), "shape", None) == (36,) and content_vote(r)]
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
        if (content_vote(row) and getattr(key, "shape", None) == (2,) and key.dtype.kind in "iu"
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


def semantics(records, text=None, stats=None):
    wanted = vocabulary.unique(text) if text is not None else None
    words = defaultdict(lambda: ([], []))
    # Limit fitting work per class, but look through the entire history for
    # rare words. Never count the same clip twice for a single word.
    for row in reversed(records):
        if not content_vote(row):
            continue
        data = row["rows"]
        legacy = "words_v2" not in data
        version, size = ("v1", 4) if legacy else ("v2", vocabulary.CAPTURE)
        ids, vectors = data.get("words_"+version), data.get("contexts_"+version)
        if (getattr(ids, "shape", None) != (size,) or ids.dtype.kind not in "iu" or vectors is None
                or vectors.ndim != 2 or vectors.shape[0] != size or vectors.dtype != np.uint8):
            continue
        seen = set()
        for key, vector in zip(ids.tolist(), vectors):
            if not key or key in seen or (wanted is not None and key not in wanted):
                continue
            seen.add(key)
            group = words[key][int(row["reward"] > 0)]
            if len(group) < 32:
                group.append(vector)

    supported = 0
    ranked = []
    for key, (neg, pos) in words.items():
        if min(len(neg), len(pos)) < 2:
            continue
        widths = {v.size for v in neg+pos}
        if len(widths) > 1 and widths != {5120, vocabulary.CHANNELS}:
            continue
        supported += 1
        cols = vocabulary.channels(max(widths)) if len(widths) > 1 else None
        examples = []
        for label, group in enumerate((neg, pos)):
            for vector in group:
                if cols is not None and vector.size > len(cols):
                    vector = vector[cols]
                x = vector.astype(np.float32)-128
                examples.append((x / max(np.linalg.norm(x), 1e-8), label))
        direction = contrast(examples)
        if direction is None:
            continue
        # Reward separation and shrink estimates with few opposing examples.
        projections = np.stack([x for x, _ in examples]) @ direction
        n = len(neg)
        score = (projections[n:].mean()-projections[:n].mean()) / (1+1/n+1/len(pos))
        ranked.append((float(score), key, direction))
    if stats is not None:
        stats.update(history=len(words), supported=supported, passed=len(ranked))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return {str(key): base64.b64encode(direction.astype("<f2").tobytes()).decode()
            for _, key, direction in ranked[:vocabulary.EDITS]}
