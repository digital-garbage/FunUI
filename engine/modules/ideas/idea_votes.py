"""What rated clips say about the ideas they were given."""
import math
from itertools import chain, islice, zip_longest

from . import own_ideas, phrases

OTHERS = .3                      # what a rating of another prompt counts
MEMORY = 30                      # ratings after which a vote counts half, so a change of taste gets through

SAID = .5                        # what a rating counts for the pieces of the clip's own prompt: the video had them, but among much else
PARTLY = -.5                     # the vote for the ideas of a clip that lacked something of its prompt
FIRST = .25                      # how likely an idea nothing is known about is to spoil a clip
CHANCE = .1                      # how likely a clip is disliked for something no idea did
BLAME = 1.5                      # what one complaint counts in all
ROUNDS = 8
MIXED = 3000                     # pairs sent with a run, the clearest ones
HINT = .5                        # what the order of actions in prompts counts beside ratings
ROOM = 24                        # ideas one prompt may get, and kept beside a clip
AROUND = 200                     # rated clips sent along with the words around their ideas, the latest ones
TOGETHER = 2000                  # prompts and shortcuts sent along for what they mention together, the latest ones
LATER = 48                       # those of the later prompts of a streamed clip


def record(ideas, room=ROOM):
    """[(phrase number, kind)] -> [room, 2] numbers, always the same size, filled up with zeros."""
    import torch
    out = torch.zeros(room, 2, dtype=torch.long, device="cpu")
    for i, (key, kind) in enumerate(ideas[:room]):
        out[i, 0], out[i, 1] = key, 1 + phrases.KINDS.index(kind)
    return out


def ideas_of(row):
    """[(phrase number, kind)] of a rated clip, None when it was given none."""
    held = row["rows"].get("ideas_v2")
    if held is None or held.ndim != 2 or held.shape[1] != 2:
        return None
    later = row["rows"].get("ideas_later_v1")
    held = [*held, *later] if later is not None and later.ndim == 2 and later.shape[1] == 2 else held
    return [(int(key), phrases.KINDS[int(kind) - 1]) for key, kind in held if key and 0 < kind <= len(phrases.KINDS)] or None


def shown(row):
    """Whether the video model read the clip's own prompt."""
    return "prompt_dropped_v1" not in row["rows"]


def vote(row, kind):
    """1, -1, PARTLY, or 0 when the rating says nothing about ideas of this kind."""
    faults = row.get("faults") or {}
    if not faults:
        return 1 if row["reward"] > 0 else -1
    if "adherence" in faults:
        return PARTLY if faults["adherence"] == "missing" else -1        # which of them, _guilt works out
    composition = faults.get("composition")
    if kind == "camera" and composition in ("camera", "framing") or kind == "action" and "motion" in faults \
            or kind in ("scene", "look") and composition in ("placement", "wrong"):
        return -1
    if set(faults) <= {"variability", "quality"}:
        return 0
    return 1


def _there(row, n):
    """How much more each of a clip's n ideas was looked at in the region marked as unwanted than elsewhere. All 1 without a mark."""
    cell = (row.get("marks") or {}).get("cell")
    seen = row["rows"].get("ideas_at_v1")
    if cell is None or seen is None or seen.shape not in ((16, 16), (ROOM, 16)):
        return [1.] * n
    seen = seen[:n].astype(float)
    spread = seen.std(1)
    there = [math.exp(max(-2., min(2., (x[cell] - x.mean()) / d))) if math.isfinite(d) and d > 1e-6 else 1. for x, d in zip(seen, spread)]
    return there + [1.] * (n - len(there))


def _guilt(votes, there, doubts):
    """How much of a complaint each idea answers for, 0 to 1. doubts: how likely each one is to spoil a clip, by its record. One spoiled idea is
    enough for a dislike, so a clear culprit clears the others of the clip. Without one, they share it. A like is for all of them."""
    at = [i for i, v in enumerate(votes) if v < 0]
    odds = {i: min(.95, doubts[i] * there[i]) for i in at}
    fine = math.prod(1 - x for x in odds.values()) * (1 - CHANCE)
    return [min(1., BLAME * odds[i] / (1 - fine)) if i in odds else 1. for i in range(len(votes))]


def _credit(clips, shared=None):
    """[(numbers, votes, there, weight)] -> {number: [sum of votes, weight]}. shared: a list that gets each clip's [(number, vote as far as the idea
    answers for it)]. Which idea a complaint is about depends on their records, and those on
    the complaints, so both are worked out in turns. An idea that was in liked clips too gets less of the next complaint."""
    doubt = {}
    for turn in range(ROUNDS):
        held, seen = {}, {}
        for keys, votes, there, weight in clips:
            for key, v, share in zip(keys, votes, _guilt(votes, there, [doubt.get(k, FIRST) for k in keys])):
                if v:
                    total, past = held.setdefault(key, [0., 0.]), seen.setdefault(key, [0., 0.])
                    total[0] += v * weight * share
                    total[1] += weight * share
                    past[0] += (v < 0) * weight * share / BLAME
                    past[1] += weight
        if shared is not None and turn == ROUNDS - 1:
            shared += [[(k, v * x) for k, v, x in zip(keys, votes, _guilt(votes, there, [doubt.get(k, FIRST) for k in keys])) if v] for keys, votes, there, _ in clips]
        doubt = {k: (bad + 2 * FIRST) / (n + 2) for k, (bad, n) in seen.items()}
    return held


def collect(rows, local):
    """What the server draws with. votes: {phrase number: [sum of votes, weight]} from all rated clips, clips: how many those are, here: how many of them had a prompt like this one,
    resting: the ideas of the latest ones, newest first. local: the clips with a prompt like this one."""
    near = {id(r) for r in local}
    votes, resting, clips, here, rated = {}, [], 0, 0, []

    def count(key, v, weight):
        total = votes.setdefault(str(key), [0., 0.])
        total[0] += v * weight
        total[1] += weight

    nearby = []
    for age, row in enumerate(reversed(rows)):
        ideas = ideas_of(row)
        if not row["reward"]:
            continue
        said = row["rows"].get("said_v1")
        v = 0 if "adherence" in (row.get("faults") or {}) else vote(row, None)      # what the prompt asked for is not to blame
        if said is not None and v and shown(row):
            for key in said.ravel():
                if key:
                    count(int(key), v, SAID * OTHERS * 2 ** (-age / MEMORY))
        if ideas is None:
            continue
        clips += 1
        here += id(row) in near
        nearby.append(id(row) in near)
        if clips <= 3:
            resting.append([str(key) for key, _ in ideas])
        weight = (1. if id(row) in near else OTHERS) * 2 ** (-age / MEMORY)
        rated.append(([key for key, _ in ideas], [vote(row, kind) for _, kind in ideas], _there(row, len(ideas)), weight))
    shares = []
    for key, (v, weight) in _credit(rated, shares).items():
        if weight:
            count(key, v / weight, weight)
    if not votes and not clips:
        return {}
    # Keep the same fractional blame and recency as the global vote. A long
    # history elsewhere should not make an unfamiliar setting look familiar.
    local_votes = {}
    for close, clip, parts in zip(nearby, rated, shares):
        if close:
            for key, v in parts:
                local_votes[str(key)] = local_votes.get(str(key), 0.) + v * clip[-1]
    return {"local_votes": {k: round(v, 4) for k, v in local_votes.items()},
            "votes": {k: [round(a, 4), round(b, 4)] for k, (a, b) in votes.items()},
            "resting": resting, "clips": clips, "here": here}


def orders(rows, local, actions, written, sentences=()):
    """[[number, number, how well the second action goes after the first, -1 to 1]]. actions: the numbers of all phrases that are actions, written: own_ideas.order.
    The order in prompts is a hint, ratings of clips with that order decide."""
    near, held = {id(r) for r in local}, {}
    for age, row in enumerate(reversed(rows)):
        v = vote(row, "action")
        if not row["reward"] or not v:
            continue
        weight = (1. if id(row) in near else OTHERS) * 2 ** (-age / MEMORY)
        added, said = row["rows"].get("order_v1"), row["rows"].get("said_v1") if shown(row) else None
        # Sentences extracted alongside their parts are alternatives, not later
        # actions. Only actual draws teach their position in a sequence.
        for keys, part, omit in ((added, 1., ()), (said, SAID, sentences)):
            found = [] if keys is None else own_ideas.pairs([int(k) for k in keys.ravel() if int(k) in actions and int(k) not in omit])
            for pair in found:                                               # one bad order is enough for a complaint, so the orders share it
                total = held.setdefault(pair, [0., 0.])
                share = weight * part * (min(1., BLAME / len(found)) if v < 0 else 1.)
                total[0] += v * share
                total[1] += share
    out = []
    for a, b in {**written, **held}:
        if a in actions and b in actions:
            there, back = written.get((a, b), 0), written.get((b, a), 0)
            total, weight = held.get((a, b), (0., 0.))
            score = HINT * (there - back) / (there + back + 1) + total / (weight + 1)
            if abs(score) > .02:
                out.append([a, b, round(max(-1., min(1., score)), 3)])
    return out


def wanted(local):
    """The kinds of ideas the ratings of this prompt keep asking to change, until a clip comes without that complaint."""
    out = set()
    for row in local:
        if row["reward"]:
            complained = {kind for kind in ("action", "camera", "scene") if (row.get("faults") or {}) and vote(row, kind) < 0
                          and not (kind == "action" and row["faults"].get("motion") == "excessive")}      # less of it is wanted, not another one
            if "adherence" not in (row.get("faults") or {}):
                out = complained if row.get("faults") or row["reward"] > 0 else out
    return sorted(out)


def mixes(rows, local):
    """[[number, number, how much better or worse two ideas did together than each of them does elsewhere, -1 to 1]]."""
    near, both, alone = {id(r) for r in local}, {}, {}
    for age, row in enumerate(reversed(rows)):
        ideas = ideas_of(row) if row["reward"] else None
        if ideas is None:
            continue
        weight = (1. if id(row) in near else OTHERS) * 2 ** (-age / MEMORY)
        voted = [(key, v) for key, kind in ideas[:ROOM] if (v := vote(row, kind))]
        for i, (a, v) in enumerate(voted):
            total = alone.setdefault(a, [0., 0.])
            total[0] += v * weight
            total[1] += weight
            for b, u in voted[i + 1:]:
                total = both.setdefault((min(a, b), max(a, b)), [0., 0.])
                total[0] += (u + v) / 2 * weight
                total[1] += weight
    out = []
    for (a, b), (total, weight) in both.items():
        apart = [(alone[k][0] - total) / (alone[k][1] - weight + 1) for k in (a, b)]
        if all(alone[k][1] - weight > .25 for k in (a, b)):                    # both were also seen without the other
            score = total / (weight + 1) - sum(apart) / 2
            if abs(score) > .15:
                out.append([a, b, round(max(-1., min(1., score)), 3)])
    return sorted(out, key=lambda x: -abs(x[2]))[:MIXED]


def around(rows, offered):
    """[[places of the pieces of the clip's prompt, its vote, [[place of an idea, its share of the vote]]]], the latest clip first. Places are those
    in offered, the phrases sent with the run. An idea can be good beside some words and bad beside others."""
    place = {phrases.key(p): i for i, (_, p) in enumerate(offered)}
    out, clips = [], []
    for row in reversed(rows):
        said = row["rows"].get("said_v1")
        if not row["reward"] or said is None or len(out) == AROUND:
            continue
        ideas = ideas_of(row) or []
        out.append([[place[int(k)] for k in said.ravel() if int(k) in place], 0 if "adherence" in (row.get("faults") or {}) or not shown(row) else vote(row, None)])
        clips.append(([k for k, _ in ideas], [vote(row, kind) for _, kind in ideas], _there(row, len(ideas)), 1.))
    shares = []
    _credit(clips, shares)
    return [[*x, [[place[k], round(v, 3)] for k, v in got if k in place]] for x, got in zip(out, shares) if x[0]]


def together(rows, scenes, groups, offered, full=False):
    """[places in offered of the phrases one prompt or shortcut mentions], for those with at least two. Rated clips stand in for prompts from before scenes were kept."""
    place = {phrases.key(p): i for i, (_, p) in enumerate(offered)}
    held, known = [], {k for s in scenes for k in s}
    for row in rows:
        said = row["rows"].get("said_v1")
        keys = [] if said is None else [int(k) for k in said.ravel() if k]
        if keys and not set(keys) <= known:
            held = own_ideas.with_scene(held, keys)
    def eligible(source):
        for scene in source:
            indices = [place[k] for k in scene if k in place]
            if len(indices) > 1:
                yield indices

    # Only eligible groups use a slot. Alternate sources so a long history cannot
    # crowd out every shortcut, and either source can use the other's spare room.
    history = eligible(chain(reversed(scenes), reversed(held)))
    replacements = eligible([phrases.key(p) for _, p in group] for group in groups)
    merged = (s for pair in zip_longest(history, replacements) for s in pair if s)
    return list(merged if full else islice(merged, TOGETHER))
