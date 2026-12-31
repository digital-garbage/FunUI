"""Learn small, signed deviations from a clip's shared interpretation, keyed by content word."""
import hashlib
import re

import numpy as np

from . import vocabulary

KEYS = "concept_keys_v1"
DELTAS = "concept_deltas_v1"
LIMIT = 256


def words(text):
    for match in re.finditer(r"[^\W\d_]{3,}", text):
        word = match[0].casefold()
        if word not in vocabulary.SKIP:
            yield int.from_bytes(hashlib.blake2b(word.encode(), digest_size=7).digest(), "big"), match.span()


def choose(run, history, signs, weights, exploration):
    """One vote per word and clip. Old global-only votes stay in the shared direction."""
    from .interpretation import SHARES, unit
    wanted = dict.fromkeys(k for k, _ in words(run.prompt + "\n" + getattr(run, "timed_text", "")))
    keys = list(wanted)[:LIMIT]
    slots = {key: i for i, key in enumerate(keys)}
    total = np.zeros((len(keys), 3))
    mass = np.zeros(len(keys))
    for (row, _), sign, weight in zip(history, signs, SHARES @ weights):
        ids, shifts = (row["rows"].get(name) for name in (KEYS, DELTAS))
        if not sign or not (isinstance(ids, np.ndarray) and ids.ndim == 1 and ids.dtype.kind in "iu"
                            and 0 < len(ids) <= LIMIT and len(np.unique(ids)) == len(ids)
                            and isinstance(shifts, np.ndarray) and shifts.shape == (len(ids), 3)
                            and shifts.dtype.kind == "f" and np.isfinite(shifts).all()
                            and np.abs(shifts).max() <= 1.):
            continue
        for key, shift in zip(ids.tolist(), shifts):
            if key in slots:
                i = slots[key]
                total[i] += weight * sign * shift / max(.15, np.linalg.norm(shift))
                mass[i] += weight
    result = {}
    for i, key in enumerate(keys):
        # A stable draw per word leaves unrelated words untouched when the prompt is edited.
        rng = np.random.default_rng([int(run.seed or 0) % (1 << 64), key])
        learned = .85 * total[i] / (1 + mass[i])
        noise = .95 * exploration * unit(rng.standard_normal(3)) / (1 + np.linalg.norm(learned))
        delta = learned + noise
        if np.linalg.norm(delta) > 1e-6:
            result[str(key)] = [(delta / max(1., np.linalg.norm(delta) / .85)).tolist(),
                                bool(np.linalg.norm(learned) > 1e-6)]
    return result


def locate(plan, text, placement, tags, start, stop, skip=0):
    """Map all pieces of each word to verified text rows. Leave anchors and references alone."""
    if not plan or not placement or tags is None:
        return {}
    base, offsets = placement
    flags = tags.cpu().tolist()
    found = {}
    for key, (left, right) in words(text):
        if left < skip or str(key) not in plan:
            continue
        rows = [base+i for i, (a, b) in enumerate(offsets) if left < b and a < right]
        if rows and all(start <= j < stop and flags[j] == 1 for j in rows):
            found.setdefault(key, []).extend(j-start for j in rows)
    return found
