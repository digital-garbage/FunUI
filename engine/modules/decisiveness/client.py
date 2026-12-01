"""Decisiveness on this computer: the rated runs (log k, schedule length, rating) go with the run; the server picks k for its schedule."""

KIND = "decisiveness"


def prepare(run):
    s = run.settings
    if s.get("mode") == "manual":
        run.note(f"manual level {float(s.get('level', 0.0)):g}")
        return {"mode": "manual", "level": float(s.get("level", 0.0))}, {}
    if run.taste is None:
        raise LookupError("off: learning needs a Taste key, set one, or pick 'My value'")
    history = [[float(r["rows"]["logk"]), float(r["reward"]), int(r["rows"].get("steps", 0))]
               for r in run.taste.rows(KIND, blind_to="image") if "logk" in r["rows"]]
    run.note(f"key {run.taste.key!r}: {len(history)} rating(s) held")
    return {"mode": "learned", "history": history, "frozen": bool(run.taste.frozen)}, {}
