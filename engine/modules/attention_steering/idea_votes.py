"""What rated clips say about the ideas they were given."""
from . import phrases

OTHERS = .3                      # what a rating of another prompt counts
MEMORY = 30                      # ratings after which a vote counts half, so a change of taste gets through

SAID = .5                        # what a rating counts for the pieces of the clip's own prompt: the video had them, but among much else
ROOM = 16                        # ideas kept beside one clip


def record(ideas):
    """[(phrase number, kind)] -> [ROOM, 2] numbers, always the same size, filled up with zeros."""
    import torch
    out = torch.zeros(ROOM, 2, dtype=torch.long, device="cpu")
    for i, (key, kind) in enumerate(ideas[:ROOM]):
        out[i, 0], out[i, 1] = key, 1 + phrases.KINDS.index(kind)
    return out


def ideas_of(row):
    """[(phrase number, kind)] of a rated clip, None when it was given none."""
    held = row["rows"].get("ideas_v2")
    if held is None or held.ndim != 2 or held.shape[1] != 2:
        return None
    return [(int(key), phrases.KINDS[int(kind) - 1]) for key, kind in held if key and 0 < kind <= len(phrases.KINDS)] or None


def vote(row, kind):
    """1, -1, or 0 when the rating says nothing about ideas of this kind."""
    faults = row.get("faults") or {}
    if not faults:
        return 1 if row["reward"] > 0 else -1
    if "adherence" in faults:
        return -1                                          # the ideas got in the prompt's way
    composition = faults.get("composition")
    if kind == "camera" and composition in ("camera", "framing") or kind == "action" and "motion" in faults \
            or kind in ("scene", "look") and composition in ("placement", "wrong"):
        return -1
    if set(faults) <= {"variability", "quality"}:
        return 0
    return 1


def collect(rows, local):
    """What the server draws with. votes: {phrase number: [sum of votes, weight]} from all rated clips, clips: how many those are, here: how many of them had a prompt like this one,
    resting: the ideas of the latest ones, newest first. local: the clips with a prompt like this one."""
    near = {id(r) for r in local}
    votes, resting, clips, here = {}, [], 0, 0

    def count(key, v, weight):
        total = votes.setdefault(str(key), [0., 0.])
        total[0] += v * weight
        total[1] += weight

    for age, row in enumerate(reversed(rows)):
        ideas = ideas_of(row)
        if not row["reward"]:
            continue
        said = row["rows"].get("said_v1")
        v = vote(row, None)
        if said is not None and v:
            for key in said.ravel():
                if key:
                    count(int(key), v, SAID * OTHERS * 2 ** (-age / MEMORY))
        if ideas is None:
            continue
        clips += 1
        here += id(row) in near
        if clips <= 3:
            resting.append([str(key) for key, _ in ideas])
        weight = (1. if id(row) in near else OTHERS) * 2 ** (-age / MEMORY)
        for key, kind in ideas:
            v = vote(row, kind)
            if v:
                count(key, v, weight)
    if not votes and not clips:
        return {}
    return {"votes": {k: [round(a, 4), round(b, 4)] for k, (a, b) in votes.items()}, "resting": resting, "clips": clips, "here": here}
