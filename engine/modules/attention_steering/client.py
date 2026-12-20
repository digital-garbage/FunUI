"""Deterministic, bounded exploration of joint focus settings, local to a checkpoint."""
import hashlib
import math

from . import ID, START

KIND = ID
# Both directions can vary independently. Include single-control trials too.
TRIALS = (START, (-.03, .03), (.03, -.03), (-.03, -.03),
          (.06, 0.), (0., .06), (-.06, 0.), (0., -.06),
          (.06, .06), (-.06, .06), (.06, -.06), (-.06, -.06))


def automatic_key(manifest):
    file = ((manifest.get("model") or {}).get("files") or {}).get("denoiser") or {}
    identity = file.get("sha256") or file.get("name") or "unknown"
    return key_for(identity)


def key_for(identity):
    return "H3-focus-" + hashlib.sha256(identity.encode()).hexdigest()[:20]


ASPECTS = ("motion", "composition", "quality", "variability")


def feedback(row):
    """A detailed verdict approves every aspect that was left on Good."""
    faults = row.get("faults")
    if not faults and row.get("axis"):
        faults = {"quality" if row["axis"] == "image" else "composition": "wrong"}
    if not faults:
        return (int(row["reward"] > 0),) * 4
    return tuple(int(axis not in faults) for axis in ASPECTS)


def choose(rows):
    # Refit from the rated records so changing or clearing a vote is reversible.
    history = []
    for row in rows:
        pair = row["rows"].get("focus")
        if pair is None or pair.shape != (2,) or not row["reward"]:
            continue
        trial = tuple(round(float(x), 2) for x in pair)
        if trial in TRIALS:
            history.append((trial, feedback(row), row.get("faults", {})))

    def score(trial):
        prompt, temporal = trial
        wins, counts = [0.] * 4, [0.] * 4
        exact = 0
        for (p, t), votes, faults in history:
            if trial == (p, t):
                weights = (1.,) * 4
                exact += 1
            else:
                # Weak evidence transfers across related trials. A wrong action
                # can involve prompt interpretation as well as temporal focus.
                motion = (p == prompt if faults.get("motion") == "wrong" else t == temporal)
                quality = (abs(p), abs(t)) == (abs(prompt), abs(temporal))
                weights = (.35 * motion, .35 * (p == prompt), .2 * quality,
                           .2 * (abs(t) == abs(temporal)))
            for i, weight in enumerate(weights):
                counts[i] += weight
                wins[i] += weight * votes[i]
        estimates = [(win + 1) / (n + 2) for win, n in zip(wins, counts)]
        # One failing aspect should not disappear behind three positive votes.
        balanced = .5 * min(estimates) + .5 * sum(estimates) / len(estimates)
        return balanced + 1.0 * math.sqrt(math.log1p(len(history)) / (1 + exact))

    return max(TRIALS, key=score)


def prepare(run):
    rows = run.taste.rows(KIND)
    prompt, temporal = choose(rows)
    run.note(f"{len(rows)} model ratings, prompt {prompt:+.2f}, previous frame {temporal:+.2f}")
    return {"prompt": prompt, "temporal": temporal}, {}
