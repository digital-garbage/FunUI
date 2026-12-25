"""Client-only context and motion evidence for bounded attention choices."""
import hashlib
import random

import numpy as np

from ..attention_bandit import learn


def motion_vector(data):
    track = data.get("motion_v1")
    if track is None or track.shape != (3, 6, 4, 110) or not np.isfinite(track).all():
        return None
    # Preserve the four time bands and spatial coordinates. Confidence is
    # already included in displacement. Ignore missing depths and static clips.
    values = track.astype(np.float32)
    pan = values[..., :2] * 6  # comparable weight to the 36 individual cells
    local = values[..., 2:74]
    vector = np.concatenate((pan, local), axis=-1).ravel()
    length = np.linalg.norm(vector)
    return vector / length if length > 1 else None


def evidence(records, history, cond):
    """Context weights, transfer of motion votes and exploration interval."""
    weights = [1.] * len(history)
    transfer = [0.] * len(history)
    if not history:
        return weights, transfer, 3
    if cond is not None:
        weights = learn.weights_of(records, cond)[0]
        if max(weights) < learn.SAME:
            weights = [1.] * len(history)  # unfamiliar prompt: use checkpoint history
    # Repetitive and inconsistent mean opposite things. Accumulate recent
    # complaints with decay. Preserve exploration even for a consistency vote.
    freedom = sum({"repetitive": 1, "inconsistent": -1}.get(f.get("variability"), 0)
                  * weights[j] * .8**(len(history)-1-j) for j, (_, _, f) in enumerate(history))
    interval = 1 if freedom >= .8 else 6 if freedom <= -.8 else 3
    if cond is None or freedom >= .8:
        return weights, transfer, interval

    # Compare separate examples, never average distinct motions together.
    # Only another compatible clip can corroborate an intervention's motion.
    examples = []
    for j in range(len(records)-1, -1, -1):
        data = records[j]["rows"]
        sim = learn.similarity(cond, data.get("cond"))
        if sim is None or sim < learn.SAME:
            continue
        vector = motion_vector(data)
        if vector is not None:
            examples.append((j, vector))
        if len(examples) == 32:
            break
    if len(examples) > 1:
        vectors = np.stack([v for _, v in examples])
        matches = (vectors @ vectors.T).clip(-1, 1)
        np.fill_diagonal(matches, -1)
        for (j, _), similarities in zip(examples, matches):
            # Require a close match. Conflicting votes cancel, and a match
            # cannot outweigh a direct rating on the actual generation.
            neighbors = [(2*history[k][1][0]-1)*float(s) for (k, _), s in zip(examples, similarities) if s > .65]
            if neighbors:
                transfer[j] = .25 * sum(neighbors) / len(neighbors)
    return weights, transfer, interval


def thompson(history, trial, wins, counts):
    # Seed with the rated choices so reopening a project or previewing a
    # plan does not silently roll another option or consume generation RNG.
    key = repr(([(pair, votes) for pair, votes, _ in history], trial)).encode()
    rng = random.Random(hashlib.sha256(key).digest())
    return [rng.betavariate(1+w, 1+max(0., n-w)) for w, n in zip(wins, counts)]


def path_prior(records, history, cond, trials):
    """Small tie-breaker only where past pre-vote forecasts beat the null.

    Validate using the executed path (row zero). Alternatives never receive
    a vote. Only borrow their relative scores from compatible prompts.
    """
    errors, suggestions = [], []
    for row, (_, votes, _) in zip(records, history):
        data = row["rows"]
        pred, null = data.get("forecast_v1"), data.get("baseline_v1")
        if (pred is None or null is None or pred.shape != (len(trials)+1, 4)
                or null.shape != (4,) or not np.isfinite(pred).all() or not np.isfinite(null).all()):
            continue
        errors.append((null-votes)**2 - (pred[0]-votes)**2)
        if (learn.similarity(cond, data.get("cond")) or 0) >= learn.SAME:
            suggestions.append(pred[1:] - pred[1:].mean(0))
    if len(errors) < 12 or not suggestions:
        return {}
    gain = np.array(errors[-48:])
    reliable = gain.mean(0) > .01 + 2*gain.std(0)/np.sqrt(len(gain))
    if not reliable.any():
        return {}
    correction = np.mean(suggestions[-6:], axis=0).clip(-.25, .25) * reliable * .1
    return dict(zip(trials, correction))


def motion_amount(data):
    """Mean displacement at confident sites, including camera travel.
    Local residual + pan reconstructs the already confidence-weighted flow.
    Missing observations must never look like a stationary shot.
    """
    track = data.get("motion_v1")
    if track is None or track.shape != (3, 6, 4, 110) or not np.isfinite(track).all():
        return None
    x = track.astype(np.float32).reshape(-1, 110)
    confidence = x[:, 74:]
    if confidence.sum() < 36:
        return None
    flow = x[:, 2:74].reshape(-1, 36, 2) + x[:, None, :2]
    return float(np.linalg.norm(flow, axis=-1).sum() / confidence.sum())


def motion_preferences(records, history):
    """Bounded tie-break among previously approved recipes for comparable shots.
    Infer no direction from a coefficient sign. Only compare actual observations.
    """
    bonus = {}
    complaints = []
    accepted = []
    for row, (pair, votes, faults) in zip(records[-32:], history[-32:]):
        reason = faults.get("motion")
        if not (all(votes) or reason in ("little", "missing", "excessive")):
            continue
        amount = motion_amount(row["rows"])
        if amount is None:
            continue
        if all(votes):
            accepted.append((pair, amount))
        else:
            complaints.append((amount, -1 if reason == "excessive" else 1))
    if complaints:
        for pair, amount in accepted:
            # Conflicting evidence cancels. Cap the contribution of any one recipe.
            changes = [direction * (amount - ref) for ref, direction in complaints]
            bonus.setdefault(pair, []).append(float(np.mean(np.clip(changes, -1, 1))))
    return {pair: .06 * float(np.mean(values)) for pair, values in bonus.items()}
