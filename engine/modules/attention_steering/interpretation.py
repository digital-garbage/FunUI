"""Local preference over three changes in the encoder's reading. Only coefficients leave the client."""
import numpy as np

from .text_dials import READINGS

ROW = "interpret_v1"
DEFAULT = (.35, .60)
BASE = np.array([.2, .4, .8])


def unit(x):
    return x / max(np.linalg.norm(x), 1e-8)


def choose(run, local, rows):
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
    target = np.array(DEFAULT)
    direction = unit(BASE)
    mass = 1.
    recent = history[-80:]
    # Subtract the common H3 response. A block's usual transformation
    # should not become a preference just because most clips were liked.
    baseline = np.mean([x[6:] for _, x in recent], axis=0) if recent else np.zeros(3)
    for age, (row, x) in enumerate(reversed(recent)):
        weight = .91**age * (1. if id(row) in nearby or not local else .25)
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
        target += weight * amounts
        mass += weight
        if not variety:
            # Contrast directions actually used and the part of H3's text
            # update along each of those axes. No raw activations are stored.
            sign = 1. if row["reward"] > 0 else -1.
            response = x[6:] - baseline
            direction += sign * weight * (x[3:6] + .35 * response / max(.02, np.linalg.norm(response)))
    rng = np.random.default_rng(int(getattr(run, "seed", 0) or 0) % (1 << 64))
    strength, exploration = target / mass
    if run.settings.get("manual_exploration"):
        exploration = float(run.settings.get("interpret_exploration", DEFAULT[1]))
    else:
        exploration = float(np.clip(exploration + rng.uniform(-.08, .08), .05, 1.))
    if run.settings.get("manual_strength"):
        strength = float(run.settings.get("interpret_strength", DEFAULT[0]))
    else:
        strength = float(np.clip(strength + exploration * rng.uniform(-.18, .18), .05, 2.))
    # Keep a preference even at maximum exploration.
    center = unit(direction) if np.linalg.norm(direction) > 1e-6 else unit(BASE)
    draw = unit(center + 2 * exploration * unit(rng.standard_normal(3)))
    return [strength, exploration, *draw.tolist()], len(history)
