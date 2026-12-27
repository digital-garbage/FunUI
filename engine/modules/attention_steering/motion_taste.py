"""Predict rough movement from interpretation trials on the client. No historical frames or text go to H3."""
import numpy as np

from . import interpretation, text_dials

# The trajectory probe samples the same six by six grid at four times.
GRID = np.stack(np.meshgrid(*([np.linspace(-1., 1., 6)] * 2), indexing="ij"), -1).reshape(36, 2)
CANDIDATES = 256


def describe(tracks):
    """[clip, step, block, time, 110] -> four ordered windows of camera and local motion.

    Recover the confidence-weighted displacement before the probe's median pan subtraction.
    Fit translation, expansion and rotation in grid coordinates. Reject outliers iteratively so
    that a moving foreground patch doesn't turn into a camera move.
    """
    tracks = tracks.astype(np.float32, copy=False)
    flow = tracks[..., 2:74].reshape(*tracks.shape[:-1], 36, 2) + tracks[..., None, :2]
    conf = tracks[..., 74:]
    support = conf.sum((1, 2))
    field = flow.sum((1, 2)) / np.maximum(support[..., None], 1e-5)
    reliable = (support > .1).sum(-1).min(-1) >= 12
    weights = np.minimum(support, 3.)
    robust = weights
    for iteration in range(5):
        w = robust[..., None] / np.maximum(robust.sum(-1, keepdims=True)[..., None], 1e-8)
        position = (w * GRID).sum(-2, keepdims=True)
        offset = (w * field).sum(-2, keepdims=True)
        xy = GRID - position
        turn = xy[..., ::-1] * [-1., 1.]
        scale = np.maximum((w * xy**2).sum((-2, -1)), 1e-6)
        zoom = (w * xy * (field - offset)).sum((-2, -1)) / scale
        roll = (w * turn * (field - offset)).sum((-2, -1)) / scale
        global_flow = offset + zoom[..., None, None] * xy + roll[..., None, None] * turn
        residual = field - global_flow
        speed = np.linalg.norm(residual, axis=-1)
        robust = weights / (1 + (speed / .18)**2)
        if iteration == 3:
            # A coherent patch can still bias the global fit. Exclude it only
            # when most of the grid supports the remaining background.
            inliers = (speed < .3) & (weights > 0)
            robust = np.where(inliers.sum(-1, keepdims=True) >= 20, weights * inliers, robust)
    # Keep the timing and direction, but forget where in the old shot the action happened.
    camera = np.concatenate((global_flow.mean(-2), zoom[..., None], roll[..., None]), -1)
    fraction = weights / np.maximum(weights.sum(-1, keepdims=True), 1e-8)
    energy = np.sqrt((fraction * speed**2).sum(-1))
    area = (fraction * np.minimum(speed / .4, 1.)).sum(-1)
    local = np.concatenate(((fraction[..., None] * residual).sum(-2), energy[..., None], area[..., None]), -1)
    return np.concatenate((camera, local), -1), reliable


def fit(x, y, weights):
    """Ridge regression with an unpenalized intercept."""
    design = np.column_stack((np.ones(len(x)), x))
    weighted = design.T * weights
    penalty = np.diag([0.] + [1.] * x.shape[1])
    return np.linalg.solve(weighted @ design + penalty, weighted @ y)


def validate(x, y, weights, groups):
    """Hold out whole prompts. Compare the real directions against both the
    other controls alone and 127 shuffled assignments with the same settings.
    Shuffle within repeated prompts so the prompt itself can't predict success.
    """
    folds = min(4, len(set(groups)))
    if folds < 2:
        return np.zeros(2)
    groups = np.asarray(groups)
    split = groups % folds
    rng = np.random.default_rng(438)
    permutations = np.tile(np.arange(len(x)), (127, 1))
    singles = []
    for group in np.unique(groups):
        indices = np.flatnonzero(groups == group)
        if len(indices) == 1:
            singles.append(indices[0])
        else:
            permutations[:, indices] = rng.permuted(permutations[:, indices], axis=1)
    if singles:
        permutations[:, singles] = rng.permuted(permutations[:, singles], axis=1)
    # Batched least squares. Row zero omits direction, row one is the actual fit.
    design = np.tile(np.column_stack((np.ones(len(x)), x)), (129, 1, 1))
    design[0, :, -3:] = 0
    design[2:, :, -3:] = x[permutations, -3:]
    errors = np.zeros((len(design), 2))
    penalty = np.diag([0.] + [1.] * x.shape[1])
    for fold in range(folds):
        train = split != fold
        inputs = design[:, train]
        weighted = inputs.swapaxes(1, 2) * weights[train]
        model = np.linalg.solve(weighted @ inputs + penalty, weighted @ y[train])
        diff = design[:, ~train] @ model - y[~train]
        errors += (diff.reshape(len(design), -1, 4, 2, 4)**2).sum((1, 2, 4))
    gain = (errors[0] - errors[1]) / np.maximum(errors[0], 1e-8)
    return np.where(errors[1] < errors[2:].min(0) - 1e-9, gain, 0.)


def controls(strength, dials, focus):
    return [strength, *dials, *(np.asarray(focus) / .1)]


def examples(history):
    """Bound the fitting cost. Missing or unobserved trials cannot teach movement."""
    found = []
    for row, trial in reversed(history):
        data = row["rows"]
        track, dials, focus = data.get("motion_v1"), data.get(text_dials.ROW), data.get("focus")
        terms = data.get("terms_v1")
        if not isinstance(terms, np.ndarray) or terms.shape != (256,) or terms.dtype.kind not in "iu":
            continue
        if not all(isinstance(v, np.ndarray) and v.shape == shape and v.dtype.kind == "f" and np.isfinite(v).all()
                   for v, shape in ((track, (3, 6, 4, 110)), (dials, (3,)), (focus, (2,)))):
            continue
        if (np.abs(track).max() > 2.01 or track[..., 74:].min() < 0 or track[..., 74:].max() > 1
                or np.abs(dials).max() > 1 or np.abs(focus).max() > .25 or abs(np.linalg.norm(trial[3:6]) - 1) > .002):
            continue
        found.append((row, trial, track, terms.tobytes(), controls(trial[1], dials, focus)))
        if len(found) == 256:
            break
    return found


def unit_rows(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)


def select(trial, current, history, nearby, center, radius, rng):
    """Choose a liked example, then sample its neighborhood within the current exploration range."""
    strength, exploration = trial[:2]
    if not exploration or not strength:
        return "fixed"
    records = examples(history)
    if not records:
        return "0 samples"
    movement, reliable = describe(np.stack([r[2] for r in records]))
    records = [r for r, good in zip(records, reliable) if good]
    count = len(records)
    if not count:
        return "no reliable samples"
    liked = np.array([r[0]["reward"] > 0 for r in records])
    if not liked.any():
        return "needs a like"
    groups = {}
    ids = [groups.setdefault(r[3], len(groups)) for r in records]
    weights = np.exp2(-np.arange(count) / 150.) * [2. if id(r[0]) in nearby else 1. for r in records]
    x = np.array([[*r[4], *r[1][3:6]] for r in records])
    y = movement[reliable].reshape(count, -1)
    gain = validate(x, y, weights, ids) if count >= 12 and liked.sum() >= 2 and len(groups) >= 2 else np.zeros(2)
    # A tiny camera residual can be very predictable even for pure local
    # movement. Require a measurable range as well as a relative improvement.
    spread = np.std(movement[reliable].reshape(count, 4, 2, 4), axis=0).max((0, 2))
    usable = (gain > .10) & (spread > .02)
    by_example = not usable.any()
    if by_example:
        # A remembered trial is a starting point, not a prediction. Even a
        # single prompt can supply examples. Ignore static or negligible motion.
        peaks = np.abs(y.reshape(count, 4, 2, 4)).max((1, 3))
        liked &= peaks.max(1) > .02
        if not liked.any():
            return "no motion in likes"
        usable = (peaks[liked] > .02).any(0)
    keep = np.tile(np.repeat(usable, 4), 4)
    y = y[:, keep]
    # Density balancing gives distinct liked movements a chance even when one is common.
    # Recent repeats lower the odds temporarily. A single example remains the target.
    scale = max(.01, np.mean(np.var(y, axis=0))**.5)
    normalized = y / scale
    distance = np.mean((normalized[liked, None] - normalized[None, :])**2, axis=-1)
    similarity = np.exp(-distance)
    odds = weights[liked] / np.sqrt(1 + similarity @ weights)
    odds /= 1 + 3 * exploration * (similarity[:, :4] @ np.exp2(-np.arange(min(4, count))))
    index = rng.choice(np.flatnonzero(liked), p=odds / odds.sum())
    noise = unit_rows(rng.standard_normal((CANDIDATES, 3)))
    candidates = unit_rows(center + radius * noise)
    candidates[np.linalg.norm(candidates, axis=1) < .999] = trial[2:]
    if by_example:
        # Stay within the usual exploration radius. Favor the liked direction
        # while retaining part of this seed's original interpretation.
        loss = -(candidates @ (x[index, -3:] + .5 * np.asarray(trial[2:])))
        usable = peaks[index] > .02
    else:
        candidates[0] = trial[2:]
        model = fit(x, y, weights)
        prediction = model[0] + current @ model[1:-3] + candidates @ model[-3:]
        loss = np.mean(((prediction - y[index]) / scale)**2, axis=1)
    # Draw among plausible variations instead of always taking a single optimum.
    best = np.argsort(loss)[:16]
    trial[2:] = candidates[rng.choice(best)].tolist()
    channels = " + ".join(label for label, use in zip(("camera", "local"), usable) if use)
    return f"example {channels}" if by_example else channels
