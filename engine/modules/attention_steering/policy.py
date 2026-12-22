"""Choose bounded focus and timing adjustments from comparable rated trials."""
import hashlib
from collections import defaultdict

import numpy as np

from . import PHASES, MAX_RANGE, blend
from .preferences import content_vote, recipes


def features(pair, gains, phases):
    p, t = np.asarray(pair, dtype=float) / .06
    depth = np.asarray(gains, dtype=float).reshape(3, 12)
    depth = np.where(depth < 0, 1., depth).mean(1) - 1.
    timing = (np.asarray(phases)-1.) * 4
    return np.r_[p, t, p*t, p*p, t*t, depth, timing,
                 np.outer([p, t], np.r_[depth, timing]).ravel()]


def fit(x, y):
    # Retain up to six independent combinations, shrinking sparse directions.
    center = x.mean(0)
    u, s, vt = np.linalg.svd(x-center, full_matrices=False)
    k = min(6, len(s))
    beta = vt[:k].T @ ((u[:, :k].T @ (y-y.mean())) * s[:k] / (s[:k]**2+4))
    return lambda z: y.mean() + (z-center) @ beta


def predictor(x, y):
    if len(y) < 32:
        return None
    split = len(y)*3//4
    train = y[:split]
    if min((train > 0).sum(), (train < 0).sum()) < 5:
        return None
    test = y[split:]
    error = test - fit(x[:split], train)(x[split:])
    if np.mean(error**2) >= .95*np.mean((test-train.mean())**2):
        return None
    return fit(x, y)


def select(rows, pair, gains, feedback, *, approved=None):
    examples, labels = [], []
    groups = defaultdict(list)
    counts = np.zeros(len(PHASES))
    totals = counts.copy()
    recent = []
    for row in rows:
        d = row["rows"]
        focus = d.get("focus")
        if not content_vote(row) or getattr(focus, "shape", None) != (2,) or not np.any(focus) or not np.all(abs(focus) <= MAX_RANGE):
            continue
        strength = d.get("blocks_v1", np.ones(36))
        if strength.shape != (36,) or not np.isin(strength, [-1, 0, .5, 1, 1.5]).all():
            continue
        schedule = d.get("phases_v1")
        if schedule is not None and (schedule.shape != (3,) or tuple(schedule) not in PHASES):
            continue
        votes = feedback(row)
        label = 1. if all(votes) else -1. if not any(votes) else -.5
        if schedule is not None:
            j = PHASES.index(tuple(schedule))
            recent.append(j)
            counts[j] += 1
            totals[j] += label
        examples.append(features(focus, strength, PHASES[0] if schedule is None else schedule))
        labels.append(label)
        key = d.get("match_v1")
        if getattr(key, "shape", None) == (16,) and key.dtype == np.uint8:
            # Same noise and prompt can still have different added ideas or action orders.
            # Include the recorded draw so this works for already rated clips too.
            ideas = tuple(d[name].tobytes() for name in ("ideas_v1", "ideas_v2", "order_v1") if name in d)
            groups[key.tobytes(), ideas].append((examples[-1], label))
    if len(labels) < 2:
        return pair, PHASES[0], False, 0
    # A seed gets one contrast even when a single clip has many reruns.
    contrasts = []
    for group in groups.values():
        yes = [x for x, y in group if y > 0]
        no = [x for x, y in group if y < 0]
        if yes and no:
            delta = np.mean(yes, 0)-np.mean(no, 0)
            norm = np.linalg.norm(delta)
            if norm > 1e-6:
                contrasts.append(delta/norm)
    model = predictor(np.stack(examples), np.asarray(labels))
    # Explore underrepresented timings periodically, without touching sampling RNG.
    # Reconstruct the interval from actual trials even at rolling capacity.
    # Exclude the immediately preceding schedule from forced trials.
    seed = repr([(r.get("prompt_id"), r["reward"]) for r in rows[-8:]]).encode()
    draw = hashlib.blake2b(seed, digest_size=2).digest()
    explore = len(recent) >= 5 and (len(set(recent[-5:])) == 1 or int.from_bytes(draw, "big") % 5 == 0)
    phase = None
    if explore:
        phase = min((i for i in range(len(PHASES)) if i != recent[-1]),
                    key=lambda i: (counts[i], i))
    candidates = [pair]
    if contrasts or model is not None:
        candidates.extend(tuple(round(float(x)*.85, 4) if i == j else x for i, x in enumerate(pair))
                          for j in range(2))
    baseline = features(pair, gains, PHASES[0])
    contrast = np.mean(contrasts, 0) if contrasts else None
    best = -np.inf
    choice = pair, PHASES[0]
    for i, timing in enumerate(PHASES):
        if phase is not None and phase != i:
            continue
        score = (totals[i]-counts[i]*np.mean(labels))/(counts[i]+6) if counts[i] >= 2 else 0.
        for candidate in candidates:
            if max(map(abs, candidate)) < .004:
                continue
            x = features(candidate, gains, timing)
            value = score + .02*(i == 0) + .005*(candidate == pair)
            if model is not None:
                value += .2*np.clip(model(x), -1., 1.)
            if contrast is not None:
                value += .25*np.tanh(contrast @ (x-baseline))
            if value > best:
                best, choice = value, (candidate, timing)
    if approved is not None:
        base, timing = choice
        reference = features(base, gains, timing)
        for key, target in recipes(rows, base).items():
            mixed = blend(base, target)
            if mixed == tuple(base):
                continue
            trial = features(mixed, gains, timing)
            # Veto a later adjustment when either validated source objects.
            if model is not None and model(trial) < model(reference)-1e-6:
                continue
            if contrast is not None and contrast @ (trial-reference) < -1e-6:
                continue
            approved[key] = target
    return choice[0], choice[1], model is not None, len(contrasts)
