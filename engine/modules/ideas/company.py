"""One idea pulls in the next: a handshake belongs to an office, an office to a meeting, a meeting to a party.

What belongs together is read from the prompts themselves: phrases mentioned in the same prompt or shortcut keep each other company. A phrase
also meets the company of phrases about the same thing, so two prompts are joined by the office that is in both.
"""

import math
from collections import Counter

LONGEST = 8                      # shared across all chains of one prompt
EXPLORE = .2                     # sometimes flatten positive scores while keeping penalties
SKIP = .15                       # sit out a competing branch for this run
GOES_ON, PULLS = .65, .25       # chance of a next link after a weak pull, and what a strong one adds to it
RARELY = .05                     # chance of a next link ratings speak against
STRONG = .5                      # a pull this strong counts in full
ALIKE = .6                       # how much of the shorter phrase, rare words counting more, the longer must have to be about the same thing
ONWARD = .7                      # what earlier links pull too counts this much less, so a chain moves on instead of retelling one prompt
WARMTH = .15                     # below 1: mostly the strongest pull, with room for others


class Company:
    """scenes: the numbers of the phrases of each prompt. words: {number: the content words of that phrase}."""

    def __init__(self, scenes, words):
        self.scenes = [s for s in (sorted({k for k in s if words.get(k)}) for s in scenes) if len(s) > 1]
        self.where = {}
        for at, s in enumerate(self.scenes):
            for k in s:
                self.where.setdefault(k, []).append(at)
        self.words, n = {k: words[k] for k in self.where}, len(self.scenes)
        common = Counter(w for k, at in self.where.items() for w in self.words[k] for _ in at)
        self.worth = {w: math.log(1 + n / c) for w, c in common.items()}
        self.size = {k: sum(self.worth[w] for w in had) for k, had in self.words.items()}

    def from_prompt(self, cues):
        """One pass over groups. A cue can activate its neighbours even when
        the cue itself would be a repeat. Discount long lists and common targets."""
        scores = {}
        for scene in self.scenes:
            sources = [k for k in scene if self.words[k] & cues]
            if not sources:
                continue
            scale = min(1., (4 / len(scene)) ** .5)
            for k in scene:
                if len(sources) == 1 and k == sources[0]:
                    continue
                scores[k] = scores.get(k, 0.) + scale
        return {k: score / len(self.where[k]) ** .5 for k, score in scores.items()}

    def pulls(self, key):
        """-> {number: 0 to 1, how often a phrase is mentioned where this one, or the same thing in other words, is}. Less for what is everywhere."""
        mine, seen, near = self.words.get(key), {}, {}
        if not mine:
            return {}
        for k, words in self.words.items():
            shared = mine & words
            alike = sum(self.worth[w] for w in shared) / min(self.size[key], self.size[k]) if shared else 0.      # an office is there in a bright office
            if alike >= ALIKE:
                for at in self.where[k]:
                    near[at] = max(near.get(at, 0.), alike)
        for at, alike in near.items():
            for k in self.scenes[at]:
                seen[k] = seen.get(k, 0.) + alike
        total = sum(near.values()) + 1                                        # one shared prompt is a hint, several are a habit
        return {k: much / total * (1 - len(self.where[k]) / (len(self.scenes) + 1)) for k, much in seen.items() if not self.words[k] <= mine}


def _pick(offers, rng, explore):
    # Exploration softens favourites without giving a floor to disliked ideas.
    scores = [min(x, 0.) + max(x, 0.) * (.2 if explore else 1.) for _, x in offers]
    peak = max(scores)
    return rng.choices(offers, [math.exp((x - peak) / WARMTH) for x in scores])[0]


def paths(company, starts, fits, rng, room):
    """Compare the live ends of all paths before each addition. Return paths including
    their roots, in order of first use. Check compatibility across paths as well."""
    trails, active, added = {}, {}, []
    roots = set(starts)
    for root in sorted(roots):
        active[root] = (company.pulls(root), {})
    while active and len(added) < min(LONGEST, room):
        options, fit = {}, {}
        for root, (pulls, known) in active.items():
            offers = []
            for key in sorted(pulls):
                if key in roots or key in added:
                    continue
                if key not in fit:
                    fit[key] = fits(key, added)
                if fit[key] is not None:
                    pull = pulls[key]
                    offers.append((key, pull - ONWARD * min(pull, known.get(key, 0.)) + fit[key]))
            if offers:
                options[root] = offers
        if not options:
            break
        if not added and len(options) > 1:
            # Drop only competing paths. An empty draw restores all viable roots.
            options = {k: v for k, v in options.items() if rng.random() >= SKIP} or options
            active = {k: active[k] for k in options}
        # A long list of weak neighbours should not win by sheer size.
        explore = rng.random() < EXPLORE
        root, _ = _pick([(k, max(x for _, x in v)) for k, v in options.items()], rng, explore)
        key, much = _pick(options[root], rng, explore)
        if rng.random() >= max(RARELY, GOES_ON + (PULLS if much > 0 else GOES_ON) * min(1., much / STRONG)):
            break
        added.append(key)
        trails.setdefault(root, [root]).append(key)
        if len(added) < min(LONGEST, room):
            pulls, known = active[root]
            for k, value in pulls.items():
                known[k] = max(value, known.get(k, 0.))
            active[root] = company.pulls(key), known
    return added, list(trails.values())
