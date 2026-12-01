"""STAS on this computer: the alpha to try is drawn from the Taste key's ratings when the run is sent."""

from shared import rated_dial

KIND = "stas"
DIAL = rated_dial.Dial(start=2.0, lo=0.5, hi=3.0, explore=0.2)


def prepare(run):
    s = run.settings
    block = int(s.get("block", 15))
    if s.get("mode") == "manual":
        alpha = float(s.get("alpha", 2.0))
        run.note(f"manual alpha {alpha:.2f} at block {block}")
        return {"alpha": alpha, "block": block, "learn": False}, {}
    if run.taste is None:
        raise LookupError("off: learning needs a Taste key, set one, or pick 'My value'")
    hist = rated_dial.history(run.taste.rows(KIND, blind_to="image"), {"b": block})
    alpha, centre, held = DIAL.pick(hist, run.taste.rng())
    run.note(f"key {run.taste.key!r}: learned alpha {centre:.2f} from {held} rating(s), trying {alpha:.2f} at block {block}")
    return {"alpha": alpha, "block": block, "learn": True}, {}
