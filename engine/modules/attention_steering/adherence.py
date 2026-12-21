"""Local evidence for missed text and unwanted spatial features."""
from collections import Counter, defaultdict

import numpy as np

from .preferences import contrast


def corrections(rows):
    marked = Counter()
    words = defaultdict(lambda: ([], []))
    regions = [[] for _ in range(16)]
    points = Counter()
    for row in rows:
        data = row["rows"]
        reason = (row.get("faults") or {}).get("adherence")
        marks = row.get("marks") or {}
        good = row["reward"] > 0
        missing = reason in ("missing", "both")
        extra = reason in ("extra", "both")
        selected = marks.get("words", [])
        if missing and selected:
            marked.update(selected)
        ids, logits = data.get("terms_k1"), data.get("scores_k1")
        if (good or (missing and not selected)) and getattr(ids, "shape", None) == (64,) and (
                getattr(logits, "shape", None) == (64,) and ids.dtype.kind in "iu"):
            for key, score in zip(ids, logits):
                if key and np.isfinite(score):
                    words[int(key)][int(good)].append(float(score))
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
    targets = [k for k, _ in marked.most_common(16)]
    if not targets:
        gaps = [(np.median(pos)-np.median(neg), k) for k, (neg, pos) in words.items()
                if min(len(pos), len(neg)) >= 2]
        if gaps and max(gaps)[0] > .05:
            targets.append(max(gaps)[1])
    result = {"words": targets} if targets else {}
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
            result.update(cell=i, direction=direction.tolist())
    return result
