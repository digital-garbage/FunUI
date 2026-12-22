"""What rated clips say about the ideas they were given."""
from . import phrases

OTHERS = .3                      # what a rating of another prompt counts
MEMORY = 30                      # ratings after which a vote counts half, so a change of taste gets through

KIND_OF = {key: kind for (kind, _), key in zip(phrases.ALL, phrases.KEYS)}


def vote(row, kind):
    """1, -1, or 0 when the rating says nothing about ideas of this kind."""
    faults = row.get("faults") or {}
    if not faults:
        return 1 if row["reward"] > 0 else -1
    if "adherence" in faults:
        return -1                                          # the ideas got in the prompt's way
    composition = faults.get("composition")
    if kind == "camera" and composition in ("camera", "framing") or kind == "action" and "motion" in faults \
            or kind == "scene" and composition in ("placement", "wrong"):
        return -1
    if set(faults) <= {"variability", "quality"}:
        return 0
    return 1


def collect(rows, local):
    """{phrase number: [sum of votes, weight]} from all rated clips. local: those with a prompt like this one."""
    near = {id(r) for r in local}
    out = {}
    for age, row in enumerate(reversed(rows)):
        ideas = row["rows"].get("ideas_v1")
        if ideas is None or not row["reward"]:
            continue
        weight = (1. if id(row) in near else OTHERS) * 2 ** (-age / MEMORY)
        for key in map(int, ideas.ravel()):
            v = vote(row, KIND_OF[key]) if key in KIND_OF else 0
            if v:
                total = out.setdefault(str(key), [0., 0.])
                total[0] += v * weight
                total[1] += weight
    return {k: [round(a, 4), round(b, 4)] for k, (a, b) in out.items()}
