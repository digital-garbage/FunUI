"""Local preference over changes in the encoder's reading. History stays on the client."""
import numpy as np

from .text_dials import READINGS

ROW = "interpret_v1"
WIDE = "interpret_wide_v1"
DEFAULT = (.35, .60)
HALF_LIVES = (150., 15.)
# Each memory gets its own normalization so more old votes cannot drown out recent changes.
SHARES = np.array([.45, .55])


def unit(x):
    return x / max(np.linalg.norm(x), 1e-8)


def memories(relevance):
    """Oldest first. The age is in rated interpretations of this reading."""
    ages = np.arange(len(relevance) - 1, -1, -1)
    return np.exp2(-ages[None, :] / np.array(HALF_LIVES)[:, None]) * relevance


def preference(samples, signs, weights):
    """Estimate direction and agreement separately. Variability-only votes have sign zero."""
    if not np.any(signs):
        return np.zeros(3), 0.
    w = weights * (signs != 0)
    mass = w.sum(axis=1)
    # Remove the common transformation before comparing H3's responses.
    response = samples[:, 6:]
    baseline = (w @ response) / mass[:, None]
    residual = response[None, :, :] - baseline[:, None, :]
    axes = samples[None, :, 3:6] + .35 * residual / np.maximum(.02, np.linalg.norm(residual, axis=2, keepdims=True))
    # Fit the three coefficients together to account for repeated draws near
    # the preferred direction. A neutral prior keeps the first vote useful.
    mean = np.einsum("mn,mnd->md", w, axes) / (mass + 2)[:, None]
    centered = axes - mean[:, None, :]
    gram = np.einsum("mn,mni,mnj->mij", w, centered, axes)
    rhs = np.einsum("mn,mnd->md", w * signs, centered)
    fit = np.linalg.solve(gram + np.eye(3), rhs[..., None])[..., 0]
    center = SHARES @ fit
    # Signed agreement with the proposed direction. Random votes also
    # yield a nonzero vector, so subtract their expected squared length.
    mixed = SHARES @ (w / mass[:, None])
    support = mixed @ (signs[:, None] * samples[:, 3:6])
    alignment = max(0., support @ unit(center))
    agreement = np.sqrt(max(0., alignment**2 - mixed @ mixed))
    # Repeating a single verdict provides little evidence for a preference.
    balance = np.minimum(w @ (signs > 0), w @ (signs < 0))
    confidence = min(1., agreement / .5) * (SHARES @ (balance / (balance + 2)))
    return center, float(confidence)


def favorites(samples, signs, weights):
    """Find up to six distinct neighborhoods with repeated likes, discount nearby dislikes."""
    axes = samples[:, 3:6]
    left = signs > 0
    mass = SHARES @ weights
    result = []
    while left.sum() >= 2 and len(result) < 6:
        # Start with the strongest remaining example, then refine around its neighbors.
        anchor = axes[np.argmax(mass * left)]
        group = left & (axes @ anchor >= .7)
        if not group.any():
            break
        left[group] = False
        if group.sum() < 2:
            continue
        direction = unit(mass[group] @ axes[group])
        support = mass[group].sum()
        opposition = mass[(signs < 0) & (axes @ direction >= .7)].sum()
        score = support * (support + 1) / (support + opposition + 1)
        if support > opposition and all(direction @ d < .75 for d, _ in result):
            result.append((direction, score))
    return result


def choose(run, local, rows, *, stats=None, plan=None):
    """Refit from executed changes. Similar scenes get full weight, others contribute a weak prior.
    A record holds the reading, both amounts, three coefficients and three model responses.
    """
    mode = READINGS.index(getattr(run, "reading", "once"))
    nearby = {id(r) for r in local}
    history = []
    for row in rows:
        x = row["rows"].get(ROW)
        if (isinstance(x, np.ndarray) and x.shape == (9,) and x.dtype.kind == "f" and np.isfinite(x).all()
                and x[0] == mode and 0 < x[1] <= 2 and 0 <= x[2] <= 1 and np.abs(x[3:]).max() <= 1.001):
            history.append((row, x.astype(float)))
    # Fit a local average of liked settings. Explicit complaints can move the
    # target even when all earlier trials used the same amounts.
    strength, exploration = DEFAULT
    center, confidence = np.zeros(3), 0.
    amounts_list, signs, relevance = [], [], []
    for row, x in history:
        relevance.append(1. if id(row) in nearby or not local else .25)
        faults = row.get("faults") or {}
        variety = faults.get("variability")
        amounts = x[1:3].copy()
        if row["reward"] <= 0 and not variety and not faults:
            # A rejected experiment votes against repeating both amounts.
            amounts = 2 * np.array(DEFAULT) - amounts
        if variety == "repetitive":
            amounts[1] += .4
        elif variety == "inconsistent":
            amounts[1] -= .4
        if faults.get("motion") == "little":
            amounts[1] += .2
        if faults.get("adherence") or faults.get("motion") == "missing":
            amounts -= [.22, .15]
        elif row["reward"] <= 0 and faults and not variety and faults.get("motion") != "little":
            amounts[0] -= .15
        amounts_list.append(amounts)
        signs.append(0. if variety else (1. if row["reward"] > 0 else -1.))
    if history:
        weights = memories(relevance)
        means = (weights @ amounts_list + DEFAULT) / (weights.sum(axis=1, keepdims=True) + 1.)
        strength, exploration = SHARES @ means
        center, confidence = preference(np.stack([x for _, x in history]), np.array(signs), weights)
    rng = np.random.default_rng(int(getattr(run, "seed", 0) or 0) % (1 << 64))
    if run.settings.get("manual_exploration"):
        exploration = float(run.settings.get("interpret_exploration", DEFAULT[1]))
    else:
        exploration = float(np.clip(exploration + rng.uniform(-.08, .08), .05, 1.))
    if run.settings.get("manual_strength"):
        strength = float(run.settings.get("interpret_strength", DEFAULT[0]))
    else:
        strength = float(np.clip(strength + exploration * rng.uniform(-.18, .18), .05, 2.))
    # The three axes point from earlier to final. With no evidence, sample
    # both signs equally. A manual zero needs a repeatable fallback across seeds.
    if history and run.settings.get("favorites"):
        modes = favorites(np.stack([x for _, x in history]), np.array(signs), weights)
        if stats is not None:
            stats["favorites"] = len(modes)
        if len(modes) > 1:
            scores = np.array([score for _, score in modes])
            index = rng.choice(len(modes), p=scores / scores.sum()) if exploration else scores.argmax()
            center, score = modes[index]
            confidence = float(score / (score + 4))
    noise = unit(rng.standard_normal(3))
    if np.linalg.norm(center) < 1e-8:
        center = unit(rng.standard_normal(3)) if exploration else unit(np.array([1., -1., 1.]))
    radius = 2 * exploration / (1 + 5 * confidence)
    direction = unit(center) + radius * noise
    draw = unit(direction) if np.linalg.norm(direction) > 1e-8 else unit(center)
    if stats is not None:
        stats.update(confidence=confidence, radius=radius)
    trial = [strength, exploration, *draw.tolist()]
    if plan is not None and run.settings.get("motion_taste"):
        from . import motion_taste
        from ..text_reading import amount
        from .text_dials import NAMES
        manual = [amount(getattr(run, "text_reading", {}), name) for name in NAMES]
        dials = manual if any(manual) else plan["text_dials"]
        controls = motion_taste.controls(strength, dials, [plan["prompt"], plan["temporal"]])
        result = motion_taste.select(trial, controls, history, nearby, unit(center), radius, rng)
        if stats is not None:
            stats["motion_taste"] = result
    if plan is not None and run.settings.get("wide_interpret"):
        # A different number of draws by Motion taste must not re-roll the extra axes.
        rng = np.random.default_rng([int(getattr(run, "seed", 0) or 0) % (1 << 64), 6])
        extra, indices = [], []
        for i, (row, _) in enumerate(history):
            x = row["rows"].get(WIDE)
            if (isinstance(x, np.ndarray) and x.shape == (9,) and x.dtype.kind == "f"
                    and np.isfinite(x).all() and x[0] == mode and np.abs(x[3:]).max() <= 1.001
                    and abs(np.linalg.norm(x[3:6]) - 1.) < .002):
                extra.append(x.astype(float))
                indices.append(i)
        axis, certainty = np.zeros(3), 0.
        if extra:
            # Prefer combinations that worked near the chosen main direction.
            match = np.stack([history[i][1][3:6] for i in indices]) @ trial[2:]
            axis, certainty = preference(np.stack(extra), np.array(signs)[indices],
                                         weights[:, indices] * (.15 + .85 * np.maximum(match, 0.)**2))
        if np.linalg.norm(axis) < 1e-8:
            axis = rng.standard_normal(3) if exploration else np.array([1., 1., -1.])
        offset = unit(axis) + 2 * exploration / (1 + 5 * certainty) * unit(rng.standard_normal(3))
        plan["wide_direction"] = unit(offset if np.linalg.norm(offset) > 1e-8 else axis).tolist()
        if stats is not None:
            stats["wide_ratings"] = len(extra)
    if plan is not None and run.settings.get("concepts"):
        from . import concepts
        plan["concepts"] = concepts.choose(run, history, signs, memories(relevance), exploration)
    return trial, len(history)
