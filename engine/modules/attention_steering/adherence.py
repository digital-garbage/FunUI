"""Local evidence for missed text and unwanted spatial features."""
from collections import Counter, defaultdict

import numpy as np

from . import MAX_RANGE
from .preferences import contrast


TIGHTER, LOOSER = .06, .04       # what one clip that missed its prompt adds to the least pull towards it, and what a picture complaint takes back


def grip(rows):
    """The least pull to the prompt these ratings ask for. It stays while clips are liked, so what works is not given up again."""
    held = 0.
    for row in rows:
        faults = row.get("faults") or {}
        if faults.get("adherence") in ("missing", "both"):
            held = min(MAX_RANGE, held + TIGHTER)
        elif "quality" in faults or not (faults or row["reward"] > 0):
            held = max(0., held - LOOSER)
    return round(held, 4)


def corrections(rows):
    marked = Counter()
    approvals = Counter()
    positions = {}
    words = defaultdict(lambda: ([], []))
    regions = [[] for _ in range(16)]
    points = Counter()
    for row in rows:
        data = row["rows"]
        reason = (row.get("faults") or {}).get("adherence")
        marks = row.get("marks") or {}
        good = row["reward"] > 0 or bool(row.get("faults") and not reason)
        missing = reason in ("missing", "both")
        extra = reason in ("extra", "both")
        selected = marks.get("words", [])
        if missing and selected:
            marked.update(selected)
            for key in selected:
                approvals[key] = 0
                positions[str(key)] = marks.get("positions", {}).get(str(key))
        ids, logits = data.get("terms_k1"), data.get("scores_k1")
        if (good or (missing and not selected)) and getattr(ids, "shape", None) == (64,) and (
                getattr(logits, "shape", None) == (64,) and ids.dtype.kind in "iu"):
            for key, score in zip(ids, logits):
                if key and np.isfinite(score):
                    key = int(key)
                    words[key][int(good)].append(float(score))
                    if good and key in marked:
                        approvals[key] += 1
                    elif missing:
                        approvals[key] = 0
        cells = data.get("cells_v1")
        if not (good or extra) or cells is None or cells.ndim != 2 or cells.shape[0] != 16:
            continue
        point = marks.get("cell")
        if extra and point is not None:
            points[point] += 1
        for i, vector in enumerate(cells):
            if extra and point is not None and i != point:
                continue
            x = vector.astype(np.float32)
            norm = np.linalg.norm(x)
            if np.isfinite(norm) and norm > 1e-6:
                regions[i].append((x/norm, good))
    # Retire only after six subsequent approvals with actual token coverage.
    # Refit from scratch so changing a rating reverses its effect.
    retired = {k for k in marked if approvals[k] >= 6}
    targets = [k for k, _ in marked.most_common() if k not in retired][:16]
    if not targets:
        gaps = [(np.median(pos)-np.median(neg), k) for k, (neg, pos) in words.items()
                if k not in retired and min(len(pos), len(neg)) >= 2]
        if gaps and max(gaps)[0] > .05:
            targets.append(max(gaps)[1])
    result = {"words": targets} if targets else {}
    chosen = {str(k): positions[str(k)] for k in targets if positions.get(str(k))}
    if chosen:
        result["positions"] = chosen
    best = 0.
    for i, examples in enumerate(regions):
        if not examples or (points and not points[i]) or len({x.size for x, _ in examples}) != 1:
            continue
        direction = contrast(examples)
        if direction is None:
            continue
        score = np.mean([float(x @ direction) * (1 if liked else -1) for x, liked in examples])
        if score > best:
            best = score
            preferred = np.median([float(x @ direction) for x, liked in examples if liked])
            result.update(cell=i, direction=direction.tolist(), preferred=float(preferred))
    return result
