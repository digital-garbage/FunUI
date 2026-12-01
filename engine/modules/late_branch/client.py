"""Late-branch guidance on this computer: the strength to try is drawn from the Taste key's ratings when the run is sent."""

import numpy as np

from shared import rated_dial

KIND = "late_branch"
DIAL = rated_dial.Dial(start=0.5, lo=0.0, hi=1.5, explore=0.15)


def prepare(run):
    s = run.settings
    branch = int(s.get("block", 43))
    if s.get("mode") == "manual":
        w = float(s.get("strength", 0.5))
        run.note(f"manual strength {w:.2f}, branch at block {branch}")
        return {"w": w, "branch": branch, "learn": False}, {}
    if run.taste is None:
        raise LookupError("off: learning needs a Taste key, set one, or pick 'My value'")
    hist = rated_dial.history(run.taste.rows(KIND, blind_to="image"), {"b": branch})
    w, centre, held = DIAL.pick(hist, run.taste.rng())
    run.note(f"key {run.taste.key!r}: learned {centre:.2f} from {held} rating(s), trying {w:.2f}, branch at block {branch}")
    return {"w": w, "branch": branch, "learn": True}, {"v": np.array(w, np.float32), "b": np.array(branch, np.int64)}
