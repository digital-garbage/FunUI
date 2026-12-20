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


def choose(rows):
    # Refit from the rated records so changing or clearing a vote is reversible.
    # A smoothed like rate plus an uncertainty bonus keeps trying alternatives.
    totals = [0] * len(TRIALS)
    likes = [0] * len(TRIALS)
    for row in rows:
        pair = row["rows"].get("focus")
        if pair is None or pair.shape != (2,) or not row["reward"]:
            continue
        trial = tuple(round(float(x), 2) for x in pair)
        if trial in TRIALS:
            i = TRIALS.index(trial)
            totals[i] += 1
            likes[i] += int(row["reward"] > 0)
    count = sum(totals)

    def score(i):
        n = totals[i]
        return (likes[i] + 1) / (n + 2) + .35 * math.sqrt(math.log1p(count) / (1 + n))

    return TRIALS[max(range(len(TRIALS)), key=score)]


def prepare(run):
    rows = run.taste.rows(KIND)
    prompt, temporal = choose(rows)
    run.note(f"{len(rows)} model ratings, prompt {prompt:+.2f}, previous frame {temporal:+.2f}")
    return {"prompt": prompt, "temporal": temporal}, {}
