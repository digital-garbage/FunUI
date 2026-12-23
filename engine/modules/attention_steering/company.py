"""One idea pulls in the next: a handshake belongs to an office, an office to a meeting, a meeting to a party.

What belongs together is read from the prompts themselves: phrases mentioned in the same prompt or shortcut keep each other company. A phrase
also meets the company of phrases about the same thing, so two prompts are joined by the office that is in both.
"""

import math
from collections import Counter

LONGEST = 8                      # ideas one chain may add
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


def chain(company, start, fits, rng, room):
    """-> [numbers] pulled in one after the other, beginning with what `start` pulls. fits(number, those already in the chain) is None for one
    that may not come, else what speaks for it beside the pull."""
    out, tip, known = [], start, {}
    while len(out) < min(LONGEST, room):
        pulls = company.pulls(tip)
        offers = [(k, pulls[k] - ONWARD * min(pulls[k], known.get(k, 0.)) + more) for k in sorted(pulls) if k != start and k not in out and (more := fits(k, out)) is not None]
        if not offers:
            break
        known = {k: max(pulls.get(k, 0.), known.get(k, 0.)) for k in pulls.keys() | known.keys()}
        best = max(x for _, x in offers)
        tip, much = rng.choices(offers, [math.exp((x - best) / WARMTH) for _, x in offers])[0]
        if rng.random() >= max(RARELY, GOES_ON + (PULLS if much > 0 else GOES_ON) * min(1., much / STRONG)):
            break
        out.append(tip)
    return out
