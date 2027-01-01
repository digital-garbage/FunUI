"""Ideas a prompt already lights up in the text reader, handed to the video model as rows beside the prompt.

The reader turns every word of a prompt into a state. Those states lie closer to things that belong with the prompt (a boxer: a gym)
than to things that do not, but nothing of that is drawn, because a prompt's rows stay about its own words. Here a few of these
neighbours, all of them pieces of the user's prompts (own_ideas.py), are drawn, with a temperature, and their own states are added after the prompt. The prompt's rows are not touched.

Ratings move the odds: what was in liked clips, and what is close to it, comes up more often, what was in disliked ones less.
"""
import functools
import hashlib
import itertools
import math
import random
import re
import time
from collections import Counter

import torch
import torch.nn.functional as F

from . import company, idea_votes, own_ideas, phrases, usual

DEPTHS = (.6, .8, 1.)            # how deep in the reader the states are compared
TEMPERATURE = .4                 # 0 would take the strongest link every time
WORDS = 4                        # a phrase is compared with this many of the prompt's nearest words, so one odd word does not decide
SLOTS = (("scene", 2), ("action", 2), ("camera", 1), ("look", 1), ("sound", 1), ("style", 1))
MORE = .7                        # each idea beyond those is this much less likely than the one before; only strong links and likes get that far
ENOUGH = 1.5                     # links this strong are added about every second time; the first thing is always added
MOSTLY = .95                     # upper limit for optional ideas
STRONG = 3.                      # links flatten out here, so the middle ones get a chance beside the few a prompt lights up most
VARIATION = 1.25                 # a new detail about a concept in the prompt
SAME = 1.                        # the most a link counts for what the prompt says itself, or its own pieces would win every draw
REACH = 5.                       # how far ratings can move a phrase, on the scale of the links: clear likes beat any link
DOUBT = 3.                       # ratings needed before they count half, so that one like does not settle anything
REST = 1.                        # what a phrase loses right after a clip that had it; it comes back over the next ones
TOP = .92                        # leave room for alternatives when none is disliked
FAR = .8                         # one idea of every clip is a probe: likes are left out and links count only this much, so every path gets its try
NEAR = .35                       # two phrases less alike than this teach nothing about each other
CURIOUS = .4                     # chance that a further idea is a probe too, before any clip of this prompt is rated
SETTLES = 6                      # rated clips after which extra exploration is half as likely
SETTLED = .4                     # a wish this clear is a favourite: its kind is not probed further
WORD = .5                        # what a rating of a phrase counts for others with the same word, whatever their kind
SORTS, SURE = .44, .045          # how deep in the reader phrases are told apart by kind, and how much closer another kind must be
MIXES = 2.                       # what is known of two ideas together adds to or takes from a link, on the same scale
BESIDE = 4.                      # what is known of an idea beside words like those of this prompt, on the same scale
FOLLOWS = 2.                     # what a known order adds to or takes from the link of an action, on the scale of the links
MESS = -.3                       # below this an order is taken for a bad one
ORDERED = idea_votes.ROOM         # actions of a clip whose order is kept for its rating
MUST = 4                         # words the last ratings called missing that are asked for again in one clip
SPARE = 2000                     # phrases of other Taste keys that stay read
BATCH = 256
PATIENCE = 10.                   # seconds one run spends on reading phrases it does not know yet; the rest waits for later runs


def _batches(ids):
    # Bound padding even when a batch mixes short phrases and long sentences.
    batch = []
    for i in sorted(range(len(ids)), key=lambda i: len(ids[i])):
        if batch and (len(batch) == BATCH or (len(batch) + 1) * len(ids[i]) > 8192):
            yield batch
            batch = []
        batch.append(i)
    if batch:
        yield batch


def _read(encoder, ids, taps):
    """Token lists -> the reader's states [n, taps, longest, C] on its device. The reader looks back only, so filling up at the end changes nothing."""
    if hasattr(encoder, "read"):                                             # a reader that does its own reading
        return encoder.read(ids, taps)[0]
    embed = encoder.model.embed_tokens
    device, longest = embed.weight.device, max(map(len, ids))
    dtype = torch.bfloat16 if device.type == "cuda" and encoder.compute_dtype == torch.float32 else encoder.compute_dtype      # ideas are kept in bf16 anyway
    filled = torch.tensor([row + [0] * (longest - len(row)) for row in ids], dtype=torch.long, device=device)
    x = embed(filled, out_dtype=dtype)
    return encoder.model(x, torch.arange(longest, device=device).unsqueeze(0), None, None, taps)[1]


def _read_rows(encoder, ids, taps):
    """-> (the states as _read gives them, [n, longest, W]: the rows of each as the video model takes them). Some readers hand over their
    last layer as it is; others make the rows from all their layers."""
    if hasattr(encoder, "read"):
        return encoder.read(ids, taps, rows=True)
    got = _read(encoder, ids, taps)
    return got, got[:, -1]


def _taps(encoder):
    n = len(encoder.model.layers)
    return tuple(max(1, round(n * d)) for d in DEPTHS)


def supported(encoder):
    """The video reader: what it hands over is its last layer. The image model's reader mixes several layers in a part of its own."""
    return hasattr(encoder, "model") and hasattr(encoder, "compute_dtype") and getattr(getattr(encoder, "cfg", None), "hidden_taps", 0) is None


class Memory:
    """The reader's states of all phrases and of the ordinary prompts. Made once for a loaded reader and dropped with it."""

    def __init__(self, encoder, tokenizer):
        self.taps = _taps(encoder)
        lead = {kind: tokenizer.encode_text(text) for kind, text in phrases.LEAD.items()}
        words = [tokenizer.encode_text(" " + phrase) for _, phrase in phrases.ALL]
        ids = [lead[kind] + w + tokenizer.encode_text(".") for (kind, _), w in zip(phrases.ALL, words)]
        self.names, self.kinds, self.keys = [p for _, p in phrases.ALL], [k for k, _ in phrases.ALL], list(phrases.KEYS)
        self.lead, self.base = lead, len(ids)
        self.rows, middle = self._phrases(encoder, ids, words, self.kinds)
        self.members = {k: [i for i, kind in enumerate(self.kinds) if kind == k] for k in phrases.KINDS}
        self.center, self.spread, self.unit = {}, {}, {}
        for kind, m in self.members.items():
            own = middle[:, m]
            self.center[kind], self.spread[kind] = own.mean(1, keepdim=True), own.std(1, keepdim=True).clamp_min(1e-6)
            self.unit[kind] = F.normalize((own - self.center[kind]) / self.spread[kind], dim=-1)
        self.sorts, self.sorted = max(1, round(len(encoder.model.layers) * SORTS)), {}
        plain = self._plain(encoder, tokenizer, self.names)
        self.plain_center, self.plain_spread = plain.mean(0), plain.std(0).clamp_min(1e-6)
        self.sticks = F.normalize((plain - self.plain_center) / self.plain_spread, dim=-1)
        self.ordinary = []
        for texts in (usual.SHORT, usual.FULL):
            ids = [tokenizer.encode_text(t) for t in texts]
            got = _read(encoder, ids, self.taps).half().cpu()
            self.ordinary.append([got[i, :, :len(row)].clone() for i, row in enumerate(ids)])
        self.usual = [(sum(x.shape[1] for x in texts) / len(texts), self._ordinary(texts, self.unit)) for texts in self.ordinary]

    def _phrases(self, encoder, ids, words, kinds):
        """Phrases read behind the words of their kind. -> their own states for the video model, and [taps, phrases, C] to compare with."""
        rows, middle = [None] * len(ids), [None] * len(ids)
        for part in _batches(ids):
            got, made = _read_rows(encoder, [ids[i] for i in part], self.taps)
            for j, i in enumerate(part):
                a = len(self.lead[kinds[i]])
                own = got[j, :, a:a + len(words[i])]
                rows[i] = made[j, a:a + len(words[i])].to(torch.bfloat16).cpu()
                middle[i] = own.float().mean(1).cpu()
        return rows, torch.stack(middle, 1)

    def chain(self, encoder, tokenizer, actions):
        """The rows of several actions read as one sequence, "opens a box, then waves", so that each one knows what came before it. -> a list like actions."""
        ids, ends = list(self.lead["action"]), []
        for n, i in enumerate(actions):
            begin = len(ids)
            if n:
                ids += tokenizer.encode_text(" Then" if self.names[actions[n - 1]].endswith(".") else ", then")
            ids += tokenizer.encode_text(" " + self.names[i])
            ends.append((begin, len(ids)))
        got = _read_rows(encoder, [ids], self.taps)[1][0]
        return [got[a:b].to(torch.bfloat16).cpu() for a, b in ends]

    def _plain(self, encoder, tokenizer, names):
        """[phrases, C] states of phrases read behind the same words, whatever their kind."""
        lead = tokenizer.encode_text(phrases.PLAIN)
        ids = [lead + tokenizer.encode_text(" " + p) for p in names]
        out = [None] * len(ids)
        for part in _batches(ids):
            got = _read(encoder, [ids[i] for i in part], (self.sorts,))
            for j, i in enumerate(part):
                out[i] = got[j, 0, len(lead):len(ids[i])].float().mean(0).cpu()
        return torch.stack(out)

    def _sort(self, encoder, tokenizer, names):
        """The kind of phrases that were cut as things, as the reader takes them: "tense mood" is a style. In doubt they stay things. What looks like
        a trait stays one too: whether a trait may be used was decided where its prompt was known."""
        unit = F.normalize((self._plain(encoder, tokenizer, names) - self.plain_center) / self.plain_spread, dim=-1)
        near = unit @ self.sticks.T
        kinds = [k for k in phrases.KINDS if k != "look"]
        close = torch.stack([near[:, [i for i in range(self.base) if self.kinds[i] == k]].topk(3, 1).values.mean(1) for k in kinds], 1)
        close[:, kinds.index("scene")] += SURE
        return [kinds[i] for i in close.argmax(1).tolist()]

    def _ordinary(self, texts, unit):
        # Short and full prompts apart: general words about light and mood touch the same phrases in every full prompt.
        seen = [self._near(x.float(), unit) for x in texts]
        stacked = {k: torch.stack([s[k] for s in seen]) for k in unit}
        return {k: (v.mean(0), v.std(0) + .01) for k, v in stacked.items()}

    def know(self, encoder, tokenizer, own, until=None):
        """The numbers of phrases, [(kind, phrase)], in this memory. New ones are read, a batch at a time and the last ones first; past `until`
        (time.monotonic) the rest is left for a later run."""
        own = list(dict.fromkeys(own))
        have = set(zip(self.kinds, self.names))
        new = [x for x in reversed(own) if (self.sorted.get(x[1]) if x[0] == "scene" else x[0], x[1]) not in have]
        waiting = set()
        for at in range(0, len(new), BATCH):
            if at and until is not None and time.monotonic() > until:
                waiting = set(new[at:])
                break
            self._read_in(encoder, tokenizer, new[at:at + BATCH])
        self.waiting = len(waiting)
        return self._read_in(encoder, tokenizer, [x for x in own if x not in waiting])

    def _read_in(self, encoder, tokenizer, own):
        """Read those of [(kind, phrase)] that were not read yet. -> the numbers of all of them in this memory."""
        own = list(dict.fromkeys(own))
        unsorted = [p for k, p in own if k == "scene" and p not in self.sorted]
        if unsorted:
            self.sorted.update(zip(unsorted, self._sort(encoder, tokenizer, unsorted)))
        own = [(self.sorted[p] if k == "scene" else k, p) for k, p in own]
        have = {(k, p): i for i, (k, p) in enumerate(zip(self.kinds, self.names))}
        new = [x for x in dict.fromkeys(own) if x not in have]
        if new:
            words = [tokenizer.encode_text(" " + p) for _, p in new]
            kinds = [k for k, _ in new]
            stop = tokenizer.encode_text(".")
            ids = [self.lead[k] + w + ([] if p.endswith(".") else stop) for (k, p), w in zip(new, words)]
            rows, middle = self._phrases(encoder, ids, words, kinds)
            unit = {}
            for kind in dict.fromkeys(kinds):
                at = [i for i, k in enumerate(kinds) if k == kind]
                unit[kind] = F.normalize((middle[:, at] - self.center[kind]) / self.spread[kind], dim=-1)
                self.members[kind] = self.members[kind] + [len(self.names) + i for i in at]
                self.unit[kind] = torch.cat([self.unit[kind], unit[kind]], 1)
            for (_, usual_), texts in zip(self.usual, self.ordinary):
                for kind, (mean, std) in self._ordinary(texts, unit).items():
                    usual_[kind] = torch.cat([usual_[kind][0], mean], 1), torch.cat([usual_[kind][1], std], 1)
            for at, (kind, phrase) in enumerate(new):
                have[kind, phrase] = len(self.names) + at
            self.names += [p for _, p in new]
            self.kinds += kinds
            self.keys += [phrases.key(p) for _, p in new]
            self.rows += rows
        return {have[x] for x in own}

    def _forget(self):
        self.sorted = {}
        for kind, m in self.members.items():
            n = sum(i < self.base for i in m)
            self.members[kind], self.unit[kind] = m[:n], self.unit[kind][:, :n]
            for _, usual_ in self.usual:
                usual_[kind] = tuple(x[:, :n] for x in usual_[kind])
        for name in ("names", "kinds", "keys", "rows"):
            setattr(self, name, getattr(self, name)[:self.base])

    def _near(self, states, units):
        """[taps, S, C] -> for each kind [taps, phrases]: how close the prompt's nearest words come. The first word is left out: having nothing
        before it, its state is dozens of times larger than the others and says little about the word."""
        states = states[:, 1:] if states.shape[1] > 1 else states
        n = min(WORDS, states.shape[1])
        return {k: (F.normalize((states - self.center[k]) / self.spread[k], dim=-1) @ unit.transpose(1, 2)).topk(n, dim=1).values.mean(1) for k, unit in units.items()}

    def links(self, encoder, tokenizer, prompt):
        """For each kind [phrases]: how much more this prompt lights a phrase up than ordinary prompts of its length do, in their spreads,
        and than it does the other phrases."""
        excluded = exclusions(prompt)
        if not excluded:
            return self._links(encoder, tokenizer, prompt)
        # Do not feed negated concepts to the positive side of the mapper.
        # Read them together once, so their semantic neighbours also lose weight.
        positive = NEGATION.sub(" ", prompt).strip(" ,.;:!?")
        against = self._links(encoder, tokenizer, "A scene with " + ", ".join(excluded) + ".")
        base = self._links(encoder, tokenizer, positive) if positive else {}
        return {k: base.get(k, 0.) - 2 * (x - 1).clamp_min(0.) for k, x in against.items()}      # below 1 it is hardly a link

    def _links(self, encoder, tokenizer, prompt):
        ids = tokenizer.encode_text(prompt)
        near = self._near(_read(encoder, [ids], self.taps)[0].float().cpu(), self.unit)
        (short, a), (full, b) = self.usual
        part = min(1., max(0., math.log(max(len(ids), 1) / short) / math.log(full / short)))
        out = {}
        for k in phrases.KINDS:
            z = sum(w * (near[k] - u[k][0]) / u[k][1] for w, u in ((1 - part, a), (part, b))).mean(0)
            out[k] = z - z[:sum(i < self.base for i in self.members[k])].median()
        return out


def memory(encoder, tokenizer):
    held = getattr(encoder, "_idea_memory", None)
    if held is None:
        held = Memory(encoder, tokenizer)
        object.__setattr__(encoder, "_idea_memory", held)                     # leaves with the reader when another model is loaded
    return held


SKIP = frozenset("has looks the camera subject background something someone slowly quickly with from into its over through whole place wall down away".split())


@functools.lru_cache(256)
def _heads(prompt):
    return frozenset(w[:5] for w in _words(prompt))


def _overlap(prompt, phrase):
    """What part of the words of a phrase the prompt has already, 0 to 1."""
    stems = _heads(prompt)
    own = [w[:5] for w in _words(phrase) if w not in SKIP]
    return sum(w in stems for w in own) / len(own) if own else 0.


def _said(prompt, phrase):
    """Whether the prompt already asks for this, or for half of it."""
    return _overlap(prompt, phrase) >= .5


@functools.lru_cache(65536)
def _concepts(text):
    """Compare content words across word order, plurals and common verb endings."""
    result = set()
    for word in _words(text):
        if word in EMPTY or word in ("his", "her", "their", "its", "from", "for", "she", "they", "still", "are"):
            continue
        root = re.sub(r"(?<=\w{3})(?:ing|ed|s)$", "", word)
        if root.endswith("e") and len(root) >= 4:
            root = root[:-1]
        if len(root) >= 4 and root[-1] == root[-2] and word.endswith(("ing", "ed")):
            root = root[:-1]
        result.add(root)
    return frozenset(result)


def _variation(cues, phrase):
    """A shared concept with new content, including compounds such as hand + shake."""
    words = _concepts(phrase)
    if not words - cues:
        return False
    if words & cues:
        return True
    return any(word[:n] in cues for word in words for n in range(4, len(word) - 2))


def _repeats(prompt, phrase, kind="scene"):
    """Whether a phrase would mostly say again what the prompt says: more than half of its words are there, or half of them with the main one."""
    if kind == "action":
        words = _concepts(phrase)
        return bool(words) and words <= _concepts(prompt)
    part, words = _overlap(prompt, phrase), [w for w in _words(phrase) if w not in EMPTY]
    return part > .5 or part == .5 and _overlap(prompt, words[-1 if kind in ("scene", "look", "style") else 0]) == 1


def _against(prompt, phrase, kind="look"):
    """Whether the prompt describes this part of its subject or its style in another way: black hair where it says red hair."""
    stems, own = _heads(prompt), [w[:5] for w in _words(phrase.removeprefix("has "))]
    return (kind == "style" or phrase.startswith("has ")) and bool(own) and own[-1] in stems and not all(w in stems for w in own)


EMPTY = frozenset("has look the camera subject background something someone slowly quickly with from into its over through whole place wall down away and".split())


@functools.lru_cache(65536)
def _words(text):
    return ["".join(c for c in w if c.isalpha()) for w in text.casefold().split() if sum(c.isalpha() for c in w) > 2]


@functools.lru_cache(65536)
def _stems(phrase):
    """The words of a phrase that ratings are kept for, without their endings."""
    return frozenset(re.sub(r"(?<=\w{3})(?:ing|ed|s)$", "", w) for w in _words(phrase)) - EMPTY


def word_votes(names, keys, votes):
    """{word: [sum of votes, weight]}: what the ratings of all rated phrases say about each word in them."""
    out = {}
    for phrase, (total, weight) in {n: votes[k] for n, k in zip(names, keys) if k in votes}.items():
        for w in _stems(phrase):
            held = out.setdefault(w, [0., 0.])
            held[0] += total
            held[1] += weight
    return out


def wishes(unit, names, keys, votes, words):
    """What ratings say about each phrase, -1 to 1. votes {key: (sum, weight)}; a vote also counts for phrases like the one it was about,
    and, through words (word_votes), for phrases of any kind that share a word with it."""
    if not votes:
        return torch.zeros(len(keys))
    total, weight = torch.zeros(len(keys)), torch.zeros(len(keys))
    known = [(i, *votes[k]) for i, k in enumerate(keys) if k in votes]
    if known:
        at, t, w = (list(x) for x in zip(*known))
        alike = (unit @ unit[:, at].transpose(1, 2)).mean(0)
        alike = ((alike - NEAR) / (1 - NEAR)).clamp(0, 1)
        total, weight = alike @ torch.tensor(t, dtype=alike.dtype), alike @ torch.tensor(w, dtype=alike.dtype)
    shared = []
    for name, key in zip(names, keys):
        mine, own = votes.get(key, (0., 0.)), _stems(name)                      # its own ratings are counted already
        got = [(words[w][0] - mine[0], words[w][1] - mine[1]) for w in own if w in words]
        shared.append([WORD * sum(x) / len(own) for x in zip(*got)] if got else [0., 0.])
    shared = torch.tensor(shared, dtype=total.dtype)
    return (total + shared[:, 0]) / (DOUBT + weight + shared[:, 1])


def beside(prompt, around, offered):
    """-> {phrase or word: how much better or worse than usual it did in clips whose prompts had words like this one, -1 to 1}. around: idea_votes.around.
    Words few prompts have say more about how alike two prompts are."""
    words = {i: _stems(offered[i][1]) for i in {i for said, _, ideas in around for i in (*said, *(j for j, _ in ideas)) if 0 <= i < len(offered)}}
    clips = [(frozenset().union(*(words.get(i, ()) for i in said)), [(i, idea_votes.SAID * v) for i in said if v] + ideas) for said, v, ideas in around]
    common = Counter(w for had, _ in clips for w in had)
    worth, mine = {w: math.log(1 + len(clips) / n) for w, n in common.items()}, _stems(prompt) & set(common)
    size = sum(worth[w] for w in mine)
    seen = {}
    for had, ideas in clips:
        shared, other = sum(worth[w] for w in had & mine), sum(worth[w] for w in had)
        alike = shared / math.sqrt(size * other) if shared else 0.
        for i, v in ideas:
            for name in (offered[i][1], *words[i]) if i in words else ():
                total = seen.setdefault(name, [0., 0, 0., 0.])                  # all votes, how many, votes of clips like this one, how much like it
                total[0] += v
                total[1] += 1
                total[2] += alike * v
                total[3] += alike
    return {name: max(-1., min(1., (near - alike * total / n) / (alike + 1))) for name, (total, n, near, alike) in seen.items() if alike}


# Keep the scope local. A following positive clause still supplies its own links. "Never stops smiling" asks for the smile.
NEGATION = re.compile(
    r"(?:\b(?:without|no|not|never|avoid|exclude)|n['\u2019]t)\s+"
    r"(?!(?:only|just|longer|one|matter|stop\w*|end(?:s|ing)?|ceas\w+|los(?:e|es|ing)|leav(?:e|es|ing)|forget\w*|fail\w*|break(?:s|ing)?|interrupt\w*|quite|yet|even|until|too)\b)"
    r"([^,.;:!?\n]+?)(?=[,.;:!?\n]|\s+(?:but|with|while|then|instead|except|as|because|so|until|when|where|who|which|before|after|since|if|though|although|yet)\b"
    r"|\s+and\s+(?:yet|a|an|the|his|her|their|its|he|she|they|it)\b|$)", re.I)
VAGUE = frozenset("come go get be is are been have has had do does did say know see seen want need seem care change happen make take let any anything anyone".split())


@functools.lru_cache(256)
def exclusions(prompt):
    """What the prompt says is not there, in at most six words each. A negated everyday verb alone ("does not come") names nothing to avoid."""
    found = (" ".join(text.split()[:6]) for text in NEGATION.findall(prompt))
    return tuple(text for text in found if set(re.findall(r"[a-z]+", text.lower())) - VAGUE)


# Shared grammar and generic subjects should not light up an entire dictionary.
COMMON_CUES = _concepts(" ".join(sorted(VAGUE)) + " are was were they she her his their two three both each other "
                       "people person woman man someone subject " + " ".join(own_ideas.LINK))


def _bridges(held, links, allowed, mixes):
    """Prompt -> strongly activated dictionary phrase -> positively rated partner.
    One pass over observed pairs. No recursive feedback or dense similarity matrix.
    """
    if not mixes:
        return {}
    active = {}
    for kind, members in held.members.items():
        for i, value in zip(members, links[kind].tolist()):
            if i in allowed and value > 1.:
                key = held.keys[i]
                active[key] = max(active.get(key, 0.), min(1., (value - 1.) / 2))
    bonus = {}
    for (a, b), score in mixes.items():
        if score > 0:
            for src, dst in ((a, b), (b, a)):
                if src in active:
                    bonus[dst] = max(bonus.get(dst, 0.), active[src] * score)
    return bonus


def _covered(name, others):
    """A sentence and an action it already contains are alternative suggestions."""
    words = _concepts(name)
    for other in others:
        if name.endswith(".") or other.endswith("."):
            parts = _concepts(other)
            if words and parts and (words <= parts or parts <= words):
                return True
    return False


def _bad_order(key, others, order):
    """Both directions have to be known failures before the pair is ruled out."""
    return bool(order) and any(max(order.get((other, key), 0.), order.get((key, other), 0.)) < MESS for other in others)


def draw(links, held, prompt, votes, seed, own, resting=(), rated=0, must=(), kept=(), order=None, before=(), mixes=None, wanted=(), context=None, local_votes=None, chain_fit=None, together=()):
    """-> [(number of a drawn phrase in the memory, its link, whether it is the probe)]. The same seed, prompt and ratings give the same ideas.
    own: the numbers of the user's phrases. Only these are drawn; the built-in ones are what links are measured with.
    rated: how many clips of this prompt have a rating. must: the numbers of phrases ratings called missing: they are added whatever the draw says.
    kept: the numbers of phrases an earlier prompt of the clip had; none of their kinds is drawn again.
    order: {(a, b): how well b goes after a}, by phrase numbers as in keys. before: the actions of the prompt itself, which come first.
    mixes: {(a, b): how two ideas do together}, the smaller number first.
    wanted: the kinds ratings ask to change: an idea of them is always drawn. context: what beside() says for this prompt.
    together: groups of phrase keys from history and individual shortcut replacements.
    chain_fit: optional output by phrase index, keeping the original prompt's influence at later hops."""
    rng = random.Random(seed)
    out = [(i, STRONG, False) for i in must] + [(i, float(links[held.kinds[i]][held.members[held.kinds[i]].index(i)]), False) for i in kept if i not in must]
    closed = {held.kinds[i] for i in kept}
    allowed = {i for i in own if held.kinds[i] not in closed and not _against(prompt, held.names[i], held.kinds[i])}
    excluded = exclusions(prompt)
    negatives = [(text, _concepts(text)) for text in excluded if _concepts(text)]
    denied = {i for i in allowed if any(terms <= _concepts(held.names[i]) or _said(text, held.names[i])
                                         for text, terms in negatives)}
    bridges = _bridges(held, links, allowed - denied, mixes)
    # An explicit exclusion is a last resort, even behind repeating a prompt phrase.
    own = allowed - denied or allowed
    cues = _concepts(NEGATION.sub(" ", prompt) if excluded else prompt)
    related = {}
    if together:
        # Never use a rejected phrase as a bridge. A repeated phrase can still
        # supply a cue without being drawn again.
        words = {held.keys[i]: _concepts(held.names[i]) for i in own - denied}
        graph = company.Company(together, words)
        related = graph.from_prompt(cues - COMMON_CUES)
    variations = {i for i in own if held.kinds[i] in ("scene", "action") and _variation(cues, held.names[i])}
    # A new detail can share the main noun or verb. Reordered words alone add nothing.
    repeated = {i for i in own if _concepts(held.names[i]) and _concepts(held.names[i]) <= cues}
    fresh = variations | {i for i in own - repeated if not _repeats(prompt, held.names[i], held.kinds[i])}
    # A generic subject alone does not turn the same action into a variation.
    fresh = {i for i in fresh if not held.names[i].endswith(".") or _concepts(held.names[i]) - cues - COMMON_CUES}
    own = fresh or {i for i in own if held.kinds[i] != "action"}
    counts = dict(SLOTS)
    free = {k: [i in own and i not in must for i in m] for k, m in held.members.items()}
    kinds = [k for k in phrases.KINDS if any(free[k])]
    if not kinds:
        return out
    early = 0. if must else SETTLES / (SETTLES + rated)                       # what the prompt lacks comes before new things to try
    words = word_votes(held.names, held.keys, votes)
    prepared, best = {}, {}
    for kind in kinds:
        m = held.members[kind]
        link = STRONG * torch.tanh(links[kind] / STRONG)
        said = torch.tensor([i in own and i not in variations and _said(prompt, held.names[i]) for i in m])
        link = torch.where(said, link.clamp_max(SAME), link)
        out_of_reach = ~torch.tensor(free[kind])
        keys = [held.keys[i] for i in m]
        fits = torch.zeros(len(m))
        if context:
            for j, i in enumerate(m):
                parts = [context[w] for w in _stems(held.names[i]) - _stems(prompt) if w in context]
                fits[j] = BESIDE * max(-1., min(1., context.get(held.names[i], 0.) + (WORD * sum(parts) / len(parts) if parts else 0.)))
        wish = REACH * wishes(held.unit[kind], [held.names[i] for i in m], keys, votes, words)
        rest = REST * torch.tensor([sum(.5 ** age for age, had in enumerate(resting) if k in had) for k in keys])
        rest = rest.masked_fill(wish < 0, 0)                                  # a dislike already makes it rarer
        if kind == "action" and order:
            link = link + FOLLOWS * torch.tensor([max(-1., min(1., sum(order.get((b, k), 0.) for b in before))) for k in keys])
        if variations:
            fits += torch.tensor([VARIATION if i in variations else 0. for i in m])
        if related:
            linked = torch.tensor([min(1.25, related.get(k, 0.)) for k in keys])
            fits += torch.where(links[kind] > -STRONG, 2. * linked, 0.)
        if kind == "action":
            # Encourage a second fitting action without rewarding unrelated verbs.
            fits += .65 * ((link + fits) >= 1.).float()
        if chain_fit is not None:
            # Capture prompt evidence before pair bonuses. A strong negative link
            # can still be a first pick in a sparse dictionary, never a free extra.
            relevance = (link + fits).tolist()
            for j, raw in enumerate(links[kind].tolist()):
                if free[kind][j] and raw > -STRONG:
                    chain_fit[m[j]] = relevance[j]
        if bridges:
            fits += torch.tensor([MIXES * bridges.get(k, 0.) for k in keys])
        if denied:
            fits -= torch.tensor([REACH if i in denied else 0. for i in m])
        prepared[kind] = m, keys, link, wish, rest, fits, out_of_reach
        best[kind] = float((FAR * link + wish.clamp_max(0) - rest + fits)[free[kind]].max())

    # Compare the strongest candidate per kind, so a large category does not win by size.
    options = [k for k in kinds if k in wanted] or kinds
    peak = max(best[k] for k in options)
    first_kind = rng.choices(options, [math.exp((best[k] - peak) / TEMPERATURE) for k in options])[0]
    kinds.remove(first_kind)
    kinds.insert(0, first_kind)
    for pos, kind in enumerate(kinds):
        m, keys, link, wish, rest, fits, out_of_reach = prepared[kind]
        turn = 0
        later = sum(counts[k] for k in kinds[pos + 1:])
        while len(out) < idea_votes.ROOM - (later if turn >= counts[kind] else 0):
            further = turn - counts[kind] + 1
            turn += 1
            had = {held.keys[i] for i, *_ in out}                             # one phrase may stand under two kinds
            told = " ".join(held.names[i] for i, *_ in out)                  # and "packs a suitcase" adds little to "a suitcase"
            used = _concepts(told)
            earlier = [held.names[i] for i, *_ in out]
            there = [j for j, i in enumerate(m) if not out_of_reach[j] and keys[j] not in had
                     and not _covered(held.names[i], earlier)
                     and (not _said(told, held.names[i]) or i in variations and _variation(used, held.names[i]))
                     and not (i in variations and _concepts(held.names[i]) <= used)]
            if kind == "action" and order:                                    # two that went badly in both orders are not added together
                there = [j for j in there if not _bad_order(keys[j], had, order)]
            if not there:
                break
            # The reader caches phrases in arrival order, which can differ after a reload.
            there.sort(key=lambda j: keys[j])
            settled = float(wish[there].max()) >= SETTLED * REACH
            required = not out or (kind in wanted and turn == 1)
            probe = (kind == first_kind and turn == 1) or (further < 1 and not settled and rng.random() < CURIOUS * early)
            suits = 0.
            if mixes:
                pairs = [[mixes.get((min(k, h), max(k, h)), 0.) for h in had] for k in keys]
                there = [j for j in there if min(pairs[j], default=0.) >= MESS]
                if not there:
                    break
                suits = MIXES * torch.tensor([max(-1., min(1., sum(x))) for x in pairs])
            score = (FAR * link + wish.clamp_max(0) if probe else link + wish) - rest + suits + fits
            # Weak extras should be rare even when a stronger neighbour is available.
            # Decide on the actual suggestion below, after sampling it.
            share = torch.softmax(score[there].double() / TEMPERATURE, 0)
            first = int(share.argmax())
            if len(there) > 1 and share[first] > TOP and wish[there].min() >= 0:
                left = score[there].double()
                # Do not reserve exploration probability for contrary evidence.
                left[links[kind][there] <= -STRONG] = -math.inf
                left[first] = -math.inf
                if torch.isfinite(left).any():
                    share = torch.softmax(left / TEMPERATURE, 0) * (1 - TOP)
                    share[first] = TOP
            pick = torch.searchsorted(torch.cumsum(share, 0), rng.random())
            j = there[min(int(pick), len(there) - 1)]
            out_of_reach[j] = True
            if not required:
                relevance = float(score[j])
                often = min(MOSTLY, 1 / (1 + math.exp(-2 * (relevance - ENOUGH))))
                if rng.random() >= often * MORE ** max(0, further):
                    if further >= 0:
                        break
                    continue
            total = votes.get(keys[j], (0., 0.))[0]
            close = (local_votes or {}).get(keys[j], 0.)
            evidence = -close + .1 * max(0., close - total) if close <= 0 else 0.
            if not required and evidence and rng.random() > .05 + .95 / (1. + evidence):
                continue
            out.append((m[j], float(links[kind][j]), probe))
    return out


def pull_in(chosen, held, prompt, own, together, votes, local_votes, resting, mixes, seed, kept=(), *, order=None, chain_fit=None):
    """Return all ideas and the paths that contributed, each including its starting idea."""
    keys = {held.keys[i]: i for i in sorted(own | {i for i, *_ in chosen})}
    group = company.Company(together, {k: _concepts(held.names[i]) for k, i in keys.items()})
    rng = random.Random(f"{seed}/chain")
    excluded, mixes, tired = exclusions(prompt), mixes or {}, set().union(*resting[:1])
    cues, drawn = _concepts(NEGATION.sub(" ", prompt)), [held.keys[i] for i, *_ in chosen]

    closed = {held.kinds[i] for i in kept}

    def fits(key, chain):
        i = keys.get(key)
        if i is None or i not in own or key in drawn:
            return None
        name, kind, had = held.names[i], held.kinds[i], drawn + chain
        if kind == "action" and _bad_order(key, had, order):
            return None
        if chain_fit is not None and i not in chain_fit:
            return None
        there = [keys[k] for k in had]
        if kind in closed or kind in ("camera", "style") and any(held.kinds[x] == kind for x in there):      # two of these pull a clip apart
            return None
        words, told = _concepts(name), cues.union(*(_concepts(held.names[x]) for x in there))
        if name.endswith(".") and not words - told - COMMON_CUES:
            return None
        if _covered(name, (held.names[x] for x in there)):
            return None
        if words <= told or any(_against(x, name, kind) for x in (prompt, *(held.names[x] for x in there))) or any(_concepts(x) and _concepts(x) <= words or _said(x, name) for x in excluded):
            return None
        pairs = [mixes.get((min(key, k), max(key, k)), 0.) for k in had]
        if min(pairs) < MESS:
            return None
        total, weight = votes.get(key, (0., 0.))
        close = min(0., (local_votes or {}).get(key, 0.))
        # Company pulls are usually below .5. Give direct support a modest
        # bonus and penalize drift more as the chain gets farther from the prompt.
        relevance = chain_fit[i] if chain_fit is not None else 0.
        anchor = .1 * min(STRONG, relevance) + .25 * min(0., relevance)
        drift = .04 * len(chain) * max(0., 1 - max(0., relevance) / ENOUGH)
        return (total + close) / (DOUBT + weight) + sum(pairs) / 2 - (.2 if key in tired else 0.) + anchor - drift

    starts = [held.keys[i] for i, *_ in chosen if held.keys[i] in group.where]
    if not starts or len(chosen) >= idea_votes.ROOM:
        return chosen, []
    added, paths = company.paths(group, starts, fits, rng, idea_votes.ROOM - len(chosen))
    return chosen + [(keys[k], None, False) for k in added], [[keys[k] for k in path] for path in paths]


def arrange(chosen, held, order):
    """The actions among the drawn ideas in the order that goes best, side by side where the first of them stood. Unknown orders stay as drawn: that is
    how new ones get their try. -> (all ideas, the actions)."""
    acts = [x for x in chosen if held.kinds[x[0]] == "action"]
    if len(acts) < 2:
        return chosen, acts
    def worth(row):
        return sum(order.get((held.keys[a[0]], held.keys[b[0]]), 0.) for a, b in itertools.combinations(row, 2))
    if order:
        head, tail = acts[:6], acts[6:]
        acts = list(max(itertools.permutations(head), key=worth)) + tail
    at = next(i for i, x in enumerate(chosen) if held.kinds[x[0]] == "action")
    rest = [x for x in chosen if held.kinds[x[0]] != "action"]
    return rest[:at] + acts + rest[at:], acts


def _strength(link):
    return "strong" if link >= 2.5 else "medium" if link >= 1.2 else "weak"


TOLD = ("scene", "look", "action", "camera", "sound", "style")                # the order of a prompt made of ideas


def as_prompt(ideas):
    """[(kind, phrase)], in the order of TOLD -> (a prompt made of them alone, [(first character, last + 1) of each])."""
    begin = {"look": "The subject ", "action": "The subject ", "sound": "The sound of ", "style": "The video has "}
    text, at, open_ = "", [], None
    for kind, phrase in ideas:
        whole = phrase.endswith(".")                                          # a sentence stands for itself
        if whole or kind != open_ or kind == "camera":
            text += (". " if open_ else " " if text else "") + ("" if whole else begin.get(kind, ""))
            if whole or kind not in begin:
                phrase = phrase[:1].upper() + phrase[1:]
        else:
            text += ", then " if kind == "action" else ", "
        at.append((len(text), len(text) + len(phrase)))
        text += phrase
        open_ = None if whole else kind
    return text + ("." if open_ else ""), at


def spans_in(tokenizer, text, at, rows):
    """Where the pieces of a text stand among the rows it was encoded to, [] when that cannot be told."""
    from engine.models.h3.placing import place
    if getattr(tokenizer, "no_offsets", False):
        return []
    try:
        placed = place(tokenizer, text, rows, verify=True)
    except (AttributeError, TypeError):
        placed = None
    if placed is None:
        return []
    base, offsets = placed
    out = []
    for a, b in at:
        own = [i for i, (x, y) in enumerate(offsets) if x < b and y > a]
        if not own:
            return []
        out.append((base + own[0], base + own[-1] + 1))
    return out


def add(run):
    """Add the drawn ideas to this run's prompt, or put a prompt made of them in its place. -> the numbers of the phrases, [] when there are none."""
    values = getattr(run, "values", None) or {}
    reader, prompt, x, tags = values.get("reader"), values.get("spoken"), values.get("prompt"), values.get("text_tags")
    if not callable(reader) or not prompt or x is None or tags is None:
        return []
    settings = getattr(run, "settings", None) or {}
    use = settings.get("use") or "add"
    encode = values.get("encode") if use not in ("add", "beside") else None                  # the ideas are read as a text of their own
    options = values.get("options")
    if callable(options) and options():
        run.note("Ideas: none added, because [a|b] swaps the whole prompt while the clip is made")
        return []
    plan = (run.learned or {}).get("ideas") or {}
    votes = {int(k): (float(v[0]), float(v[1])) for k, v in (plan.get("votes") or {}).items()}
    local_votes = {int(k): float(v) for k, v in (plan.get("local_votes") or {}).items()}
    offered = [(k, p) for k, p in plan.get("own") or () if k in phrases.KINDS and isinstance(p, str) and 0 < len(p) <= own_ideas.MAX_CHARS]
    sent, around = plan.get("own") or (), plan.get("around") or ()
    missing = [(k, p) for k, p in plan.get("missing") or () if k in phrases.KINDS and isinstance(p, str) and 0 < len(p) <= own_ideas.MAX_CHARS][:MUST]
    order = {(int(a), int(b)): float(s) for a, b, s in plan.get("order") or ()}
    mixes = {(int(a), int(b)): float(s) for a, b, s in plan.get("mixes") or ()}
    together = [[phrases.key(sent[i][1]) for i in s] for s in plan.get("together") or () if all(0 <= i < len(sent) for i in s)]
    resting, clips = [{int(k) for k in had} for had in plan.get("resting") or ()], int(plan.get("clips") or 0)
    rated = int(plan.get("here") or 0)
    seed = (values.get("sampling_manifest") or {}).get("seed")
    if seed is not None:                                                      # a rating changes the draw, also at the same seed
        seed = int.from_bytes(hashlib.blake2b(f"{seed}/{clips}".encode(), digest_size=8).digest(), "big")
    used, first, begun, unseen = {}, [], [], []

    def bring_back(text):
        """A prompt this computer has not cut yet goes back with the clip: one rewritten on the way, or a later one of a streamed clip."""
        if timed_opening or text != prompt or plan.get("typed") not in (None, own_ideas.digest(text)):
            unseen.append(text)
            run.capture("prompt_text", torch.tensor(list("\n".join(unseen).encode("utf-8")), dtype=torch.uint8, device="cpu"))

    timed_opening = values.get("timed_opening", False)
    if timed_opening:
        # The client replaces the unused opening with the actual timed text for ratings.
        run.capture("timed_opening", torch.ones(1, dtype=torch.uint8, device="cpu"))
    else:
        bring_back(prompt)

    def mine_for(text):
        """The phrases this prompt may get. One about children gets only its own, nothing from other prompts. Cut here again, because a prompt
        may have been rewritten or split since it was sent."""
        own = own_ideas.cut(text)
        return own if own_ideas.about_children(text) else list(dict.fromkeys(offered + own))

    def lacking(text):
        """The phrases ratings called missing, for a later prompt of the clip those it asks for."""
        if text == prompt:
            return missing
        asked_for = set(re.findall(r"[^\W\d_]+", text.casefold()))
        return [(k, p) for k, p in missing if set(re.findall(r"[^\W\d_]+", p.casefold())) - {"is", "has", "looks", "someone", "a", "an", "the", "subject"} <= asked_for]

    def rows_for(text):
        """The rows of the ideas for one prompt, or the whole conditioning that takes its place; None when there are no ideas.
        A streamed clip asks again for each new prompt."""
        later, trails, began = [], [], time.monotonic()

        def work(encoder, tokenizer):
            if not supported(encoder):
                return None
            held = memory(encoder, tokenizer)
            if len(held.names) > held.base + 2 * len(offered) + SPARE:            # most of them belong to other keys by now
                held._forget()
            lacks = lacking(text)
            full = plan.get("full_dictionary") and not own_ideas.about_children(text)
            until = None if full else time.monotonic() + PATIENCE
            mine = held.know(encoder, tokenizer, mine_for(text) + lacks, until)
            if full:
                run.note(f"Ideas: full dictionary ready, {len(mine)} eligible phrases read or cached")
            later.append(held.waiting)
            must = held.know(encoder, tokenizer, lacks) if lacks else ()
            # A streamed clip keeps the looks and the style it began with, also where its prompt changes. The rest follows the new prompt.
            kept = [i for i in held.know(encoder, tokenizer, begun) if not _against(text, held.names[i], held.kinds[i])] if text != prompt and not own_ideas.about_children(text) else []
            before = [phrases.key(p) for k, p in own_ideas.cut(text) if k == "action"]
            chain_fit = {} if together else None
            chosen = draw(held.links(encoder, tokenizer, text), held, text, votes, seed, mine | set(kept), resting, rated, sorted(must, key=held.keys.__getitem__), sorted(kept, key=held.keys.__getitem__), order, before,
                          mixes, set(plan.get("wanted") or ()) if text == prompt else (), beside(text, around, sent), local_votes, chain_fit, together)
            paths = []
            if chosen and together:
                chosen, paths = pull_in(chosen, held, text, mine, together, votes, local_votes, resting, mixes, seed, kept,
                                         order=order, chain_fit=chain_fit)
            trails.append([" > ".join(held.names[i] for i in path) for path in paths])
            chosen, acts = arrange(chosen, held, order)
            if encode:
                chosen = sorted(chosen, key=lambda x: TOLD.index(held.kinds[x[0]]))
            rows = {i: held.rows[i] for i, *_ in chosen}
            if len(acts) > 1 and not encode:
                rows.update(zip([i for i, *_ in acts], held.chain(encoder, tokenizer, [i for i, *_ in acts])))
            return held, chosen, must, rows, [held.keys[i] for i, *_ in acts]

        why = "" if mine_for(text) or lacking(text) else "nothing in your prompts could be used as an idea"
        if not why:
            with torch.no_grad():
                got = reader(work)
            if got is None:
                return None
            why = "" if got[1] else "nothing was drawn for this prompt"
        if why:
            run.note(f"Ideas: none added, {why}")
            return None
        held, chosen, must, states, acts = got
        if not asked:
            begun.extend((held.kinds[i], held.names[i]) for i, *_ in chosen if held.kinds[i] in ("look", "style"))
        used.update({held.keys[i]: held.kinds[i] for i, *_ in chosen})
        first.append(len(used))
        ideas = list(used.items())
        run.capture("ideas_v2", idea_votes.record(ideas[:first[0]]))
        if ideas[first[0]:]:
            run.capture("ideas_later_v1", idea_votes.record(ideas[first[0]:], idea_votes.LATER))
        if not asked and len(acts) > 1:
            run.capture("order_v1", torch.tensor((acts + [0] * ORDERED)[:ORDERED], dtype=torch.long, device="cpu"))
        what = {"scene": "thing", "action": "action", "camera": "camera move", "look": "look", "sound": "sound", "style": "style"}
        run.note(f"Ideas added, {clips} rated clips with ideas so far: " + ", ".join(
            f"{what[held.kinds[i]]} ({'was missing' if i in must else 'pulled in' if link is None else _strength(link) + ' link'}{', probe' if probe else ''})" for i, link, probe in chosen)
                 + (f"; {len(acts)} actions as a sequence" + (", in an order you used or liked" if sum(order.get(x, 0.) for x in own_ideas.pairs(acts)) > 0 else "") if len(acts) > 1 else ""))
        took = time.monotonic() - began
        if took > 2 or later[-1]:
            run.note(f"Ideas: read in {took:.0f} s" + (f", {later[-1]} phrases of earlier prompts wait for the next runs" if later[-1] else ""))
        if text == prompt and plan.get("wanted"):
            run.note("Ideas: looking for another " + " and ".join(what[k] for k in plan["wanted"] if k in what) + ", as your ratings ask")
        # The words are the user's own, so they stand on a line of their own: the one above can be shared without them.
        run.note("Idea words from your prompts: " + "; ".join(held.names[i] for i, *_ in chosen)
                 + (". One led to the next: " + " | ".join(trails[-1]) if trails[-1] else ""))
        if encode:
            told, at = as_prompt([(held.kinds[i], held.names[i]) for i, *_ in chosen])
            cond = encode(told)
            values.setdefault("ideas_told", told)                               # what the video model reads in place of the prompt
            if "idea_rows" not in values:
                with torch.no_grad():
                    values["idea_rows"] = reader(lambda _, tokenizer: spans_in(tokenizer, told, at, cond.embeds.shape[1]))
            return cond
        if "idea_rows" not in values:                                           # where the rating looks for what caused it
            at = values["prompt"].shape[1]
            values["idea_rows"] = []
            for i, *_ in chosen:
                values["idea_rows"].append((at, at + len(states[i])))
                at += len(states[i])
        return torch.cat([states[i] for i, *_ in chosen])

    def drop_prompt():
        """From here on the video model reads no word of the prompt, so nothing may look for its words."""
        values.update(prompt_dropped=True, own_prompt=False, placed=None)
        run.capture("prompt_dropped_v1", torch.ones(1, dtype=torch.uint8, device="cpu"))
        run.note("Ideas: your prompt is left out, the video model reads the ideas and your references or pictures")

    others = []                                   # (the ideas' rows the model is given, the prompt's rows and tags): "Switch between"
    said = []

    def switch(step, steps, embeds):
        """The prompt's conditioning at the steps where it has its turn, None where the ideas are read."""
        values["prompt_turn"] = False
        for given, prompt_rows, prompt_tags in others:
            if given is embeds:
                first = max(1, min(steps - 1, round(float(settings.get("switch_at", .3)) * steps)))
                if (step < first) == (settings.get("first") == "prompt"):
                    values["prompt_turn"] = True
                    return prompt_rows, prompt_tags
        return None

    def mixed(rows, embeds, tags):
        """The conditioning the model is given: what was drawn, put together with one prompt's rows the way the person chose."""
        if use == "beside" and torch.is_tensor(rows) and torch.is_tensor(embeds):      # the model is given the prompt alone; a second answer reads both
            values.setdefault("suggested", []).append((embeds, *join(rows, embeds, tags)))
            return embeds, tags
        if rows is None or not torch.is_tensor(embeds) or torch.is_tensor(rows):
            return join(rows, embeds, tags)
        if use == "exaggerate":
            told, size = pushed(rows.embeds, rows.token_tags, embeds, tags, float(settings.get("push", 1.)))
            rows = rows._replace(embeds=told)
            if not said:
                said.append(size)
                run.note(f"Ideas: exaggerated, every word moved {size:.0%} of its own size further from your prompt")
        given, given_tags = join(rows, embeds, tags)
        if use == "switch":
            others.append((given, embeds, tags))
            run.hooks.text_switch = switch
            if not said:
                said.append(True)
                order = ("your prompt", "the ideas") if settings.get("first") == "prompt" else ("the ideas", "your prompt")
                run.note(f"Ideas: {order[0]} first, {order[1]} after {float(settings.get('switch_at', .3)):.0%} of the steps")
        return given, given_tags

    asked = {}
    rows = None
    if not timed_opening:
        rows = asked[prompt] = rows_for(prompt)

    def extend(text, embeds, token_tags):
        """The states and tags of another prompt of this clip, with ideas of its own; the same ones when the prompt is the same."""
        if text not in asked:
            try:
                bring_back(text)
                asked[text] = rows_for(text)
                if encode and use != "switch" and asked[text] is not None and not values.get("prompt_dropped"):
                    drop_prompt()
            except Exception as exc:                     # noqa: BLE001 -- the clip is worth more than its ideas
                asked[text] = None
                run.note(f"Ideas: none added to a later prompt, it stopped with an error ({type(exc).__name__}: {str(exc)[:200]})")
        return mixed(asked[text], embeds, token_tags)

    values["with_ideas"] = extend
    if rows is None:
        return []
    values["steered_prompt"], values["steered_tags"] = mixed(rows, values.get("steered_prompt", x), tags)
    if encode and use == "switch":
        values.update(own_prompt=False, placed=None)                        # at some steps the words of the prompt are not there
    elif encode:
        drop_prompt()
        values["chunk_prompt"] = values["steered_prompt"]                      # what other modules take for the text of the clip
    values["ideas_added"] = list(used)
    return list(used)


def pushed(ideas, tags, prompt, prompt_tags, strength):
    """The ideas' conditioning moved further from the prompt's: every row of its text by the same step, the difference of the two texts'
    average rows. -> (the new conditioning, how large that step is against an average row)"""
    ideas, tags = ideas.to(device=prompt.device, dtype=torch.float32).clone(), tags.to(prompt.device)
    mine, theirs = tags == 1, prompt_tags.to(prompt.device) == 1
    if not mine.any() or not theirs.any():
        return ideas, 0.
    step = strength * (ideas[0, mine].mean(0) - prompt[0, theirs].float().mean(0))
    size = float(step.norm() / ideas[0, mine].norm(dim=-1).mean().clamp_min(1e-8))
    ideas[0, mine] += step
    return ideas, size


def join(rows, embeds, tags):
    """rows: those of the ideas, or a whole conditioning that takes the place of the prompt's."""
    if rows is None:
        return embeds, tags
    if not torch.is_tensor(rows):
        return rows.embeds.to(device=embeds.device, dtype=embeds.dtype), rows.token_tags.to(device=tags.device, dtype=tags.dtype)
    rows = rows.to(device=embeds.device, dtype=embeds.dtype)
    return torch.cat([embeds, rows.unsqueeze(0)], 1), torch.cat([tags, tags.new_ones(len(rows))])
