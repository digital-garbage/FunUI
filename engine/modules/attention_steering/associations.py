"""Ideas a prompt already lights up in the text reader, handed to the video model as rows beside the prompt.

The reader turns every word of a prompt into a state. Those states lie closer to things that belong with the prompt (a boxer: a gym)
than to things that do not, but nothing of that is drawn, because a prompt's rows stay about its own words. Here a few of these
neighbours are drawn, with a temperature, and their own states are added after the prompt. The prompt's rows are not touched.

Ratings move the odds: what was in liked clips, and what is close to it, comes up more often, what was in disliked ones less.
"""
import hashlib
import math
import random

import torch
import torch.nn.functional as F

from . import idea_votes, phrases, usual

DEPTHS = (.6, .8, 1.)            # how deep in the reader the states are compared
TEMPERATURE = .35                # 0 would take the strongest link every time
WORDS = 4                        # a phrase is compared with this many of the prompt's nearest words, so one odd word does not decide
SLOTS = (("scene", 2), ("action", 1), ("camera", 1))
ENOUGH = 1.5                     # links this strong are added about every second time; the first thing is always added
RARELY, MOSTLY = .5, .95         # how often at least and at most
STRONG = 3.                      # links flatten out here, so the middle ones get a chance beside the few a prompt lights up most
REACH = 4.                       # how far ratings can move a phrase, on the scale of the links: clear likes beat any link
DOUBT = 3.                       # ratings needed before they count half, so that one like does not settle anything
REST = 1.                        # what a phrase loses right after a clip that had it; it comes back over the next ones
PROBE = .25                      # share of draws that look further: likes are left out and links count little, so every path gets its try
FAR = .25                        # what a link still counts then
NEAR = .35                       # two phrases less alike than this teach nothing about each other
BATCH = 256


def _read(encoder, ids, taps):
    """Token lists -> the reader's states [n, taps, longest, C] on its device. The reader looks back only, so filling up at the end changes nothing."""
    embed = encoder.model.embed_tokens
    device, longest = embed.weight.device, max(map(len, ids))
    filled = torch.tensor([row + [0] * (longest - len(row)) for row in ids], dtype=torch.long, device=device)
    x = embed(filled, out_dtype=encoder.compute_dtype)
    return encoder.model(x, torch.arange(longest, device=device).unsqueeze(0), None, None, taps)[1]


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
        self.rows, middle = [None] * len(ids), [None] * len(ids)
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        for at in range(0, len(order), BATCH):
            part = order[at:at + BATCH]
            got = _read(encoder, [ids[i] for i in part], self.taps)
            for j, i in enumerate(part):
                a = len(lead[phrases.ALL[i][0]])
                own = got[j, :, a:a + len(words[i])]
                self.rows[i] = own[-1].float().cpu()
                middle[i] = own.float().mean(1).cpu()
        middle = torch.stack(middle, 1)                                       # [taps, phrases, C]
        self.members = {k: [i for i, (kind, _) in enumerate(phrases.ALL) if kind == k] for k in phrases.KINDS}
        self.center, self.spread, self.unit = {}, {}, {}
        for kind, m in self.members.items():
            own = middle[:, m]
            self.center[kind], self.spread[kind] = own.mean(1, keepdim=True), own.std(1, keepdim=True).clamp_min(1e-6)
            self.unit[kind] = F.normalize((own - self.center[kind]) / self.spread[kind], dim=-1)
        # Short and full prompts apart: general words about light and mood touch the same phrases in every full prompt.
        self.usual = []
        for texts in (usual.SHORT, usual.FULL):
            ids = [tokenizer.encode_text(t) for t in texts]
            got = _read(encoder, ids, self.taps).float().cpu()
            seen = [self._near(got[i, :, :len(row)]) for i, row in enumerate(ids)]
            stacked = {k: torch.stack([s[k] for s in seen]) for k in phrases.KINDS}
            self.usual.append((sum(map(len, ids)) / len(ids), {k: (v.mean(0), v.std(0) + .01) for k, v in stacked.items()}))

    def _near(self, states):
        """[taps, S, C] -> for each kind [taps, phrases]: how close the prompt's nearest words come. The first word is left out: having nothing
        before it, its state is dozens of times larger than the others and says little about the word."""
        states = states[:, 1:] if states.shape[1] > 1 else states
        n = min(WORDS, states.shape[1])
        return {k: (F.normalize((states - self.center[k]) / self.spread[k], dim=-1) @ self.unit[k].transpose(1, 2)).topk(n, dim=1).values.mean(1) for k in phrases.KINDS}

    def links(self, encoder, tokenizer, prompt):
        """For each kind [phrases]: how much more this prompt lights a phrase up than ordinary prompts of its length do, in their spreads,
        and than it does the other phrases."""
        ids = tokenizer.encode_text(prompt)
        near = self._near(_read(encoder, [ids], self.taps)[0].float().cpu())
        (short, a), (full, b) = self.usual
        part = min(1., max(0., math.log(max(len(ids), 1) / short) / math.log(full / short)))
        out = {}
        for k in phrases.KINDS:
            z = sum(w * (near[k] - u[k][0]) / u[k][1] for w, u in ((1 - part, a), (part, b))).mean(0)
            out[k] = z - z.median()
        return out


def memory(encoder, tokenizer):
    held = getattr(encoder, "_idea_memory", None)
    if held is None:
        held = Memory(encoder, tokenizer)
        object.__setattr__(encoder, "_idea_memory", held)                     # leaves with the reader when another model is loaded
    return held


def _said(prompt, phrase):
    """Whether the prompt already asks for this, or for a part of it."""
    skip = set("the camera subject background something someone slowly quickly with from into its over through whole place wall down away".split())
    stems = {w[:5] for w in _words(prompt)}
    own = [w[:5] for w in _words(phrase) if w not in skip]
    return any(w in stems for w in own)


def _words(text):
    return ["".join(c for c in w if c.isalpha()) for w in text.casefold().split() if sum(c.isalpha() for c in w) > 2]


def wishes(unit, keys, votes):
    """What ratings say about each phrase, -1 to 1. votes {key: (sum, weight)}; a vote also counts for phrases like the one it was about."""
    known = [(i, *votes[k]) for i, k in enumerate(keys) if k in votes]
    if not known:
        return torch.zeros(len(keys))
    at, total, weight = (list(x) for x in zip(*known))
    alike = (unit @ unit[:, at].transpose(1, 2)).mean(0)
    alike = ((alike - NEAR) / (1 - NEAR)).clamp(0, 1)
    return (alike @ torch.tensor(total, dtype=alike.dtype)) / (DOUBT + alike @ torch.tensor(weight, dtype=alike.dtype))


def draw(links, held, prompt, votes, seed, resting=()):
    """-> [(index of a drawn phrase, its link)]. The same seed, prompt and ratings give the same ideas."""
    rng = random.Random(seed)
    out = []
    for kind, count in SLOTS:
        m = held.members[kind]
        link = STRONG * torch.tanh(links[kind] / STRONG)
        said = torch.tensor([_said(prompt, phrases.ALL[i][1]) for i in m])
        keys = [phrases.KEYS[i] for i in m]
        wish = REACH * wishes(held.unit[kind], keys, votes)
        rest = REST * torch.tensor([sum(.5 ** age for age, had in enumerate(resting) if k in had) for k in keys])
        for turn in range(count):
            probe = rng.random() < PROBE
            score = ((FAR * link + wish.clamp_max(0) if probe else link + wish) - rest).masked_fill(said, -1e4)
            # Whether to add anything comes first. Otherwise many weak candidates together would outweigh adding nothing.
            best = float(score.topk(min(3, len(score))).values.mean())
            often = min(MOSTLY, max(RARELY, 1 / (1 + math.exp(-2 * max(-50., best - ENOUGH)))))
            if rng.random() >= often and (kind, turn) != ("scene", 0):
                continue
            j = rng.choices(range(len(m)), torch.softmax(score.double() / TEMPERATURE, 0).tolist())[0]
            out.append((m[j], float(links[kind][j])))
            said[j] = True                                                    # not twice in one clip
    return out


def _strength(link):
    return "strong" if link >= 2.5 else "medium" if link >= 1.2 else "weak"


def add(run):
    """Add the drawn ideas to this run's prompt. -> the indices of the phrases, [] when none were added."""
    values = getattr(run, "values", None) or {}
    reader, prompt, x, tags = values.get("reader"), values.get("spoken"), values.get("prompt"), values.get("text_tags")
    if not callable(reader) or not prompt or x is None or tags is None:
        return []
    options = values.get("options")
    if callable(options) and options():
        run.note("Ideas: none added, because [a|b] swaps the whole prompt while the clip is made")
        return []
    plan = (run.learned or {}).get("ideas") or {}
    votes = {int(k): (float(v[0]), float(v[1])) for k, v in (plan.get("votes") or {}).items()}
    resting, clips = [{int(k) for k in had} for had in plan.get("resting") or ()], int(plan.get("clips") or 0)
    seed = (values.get("sampling_manifest") or {}).get("seed")
    if seed is not None:                                                      # a rating changes the draw, also at the same seed
        seed = int.from_bytes(hashlib.blake2b(f"{seed}/{clips}".encode(), digest_size=8).digest(), "big")
    used = []

    def rows_for(text):
        """The rows of the ideas for one prompt, None when there are none. A streamed clip asks again for each new prompt."""
        def work(encoder, tokenizer):
            if not supported(encoder):
                return None
            held = memory(encoder, tokenizer)
            return held, draw(held.links(encoder, tokenizer, text), held, text, votes, seed, resting)

        with torch.no_grad():
            got = reader(work)
        if got is None or not got[1]:
            return None
        held, chosen = got
        used.extend(i for i, _ in chosen if i not in used)
        run.capture("ideas_v2", idea_votes.record([(phrases.KEYS[i], phrases.ALL[i][0]) for i in used]))
        run.note(f"Ideas added ({clips} rated clips with ideas so far): " + ", ".join(f"{phrases.ALL[i][1]} ({_strength(link)} link)" for i, link in chosen))
        return torch.cat([held.rows[i] for i, _ in chosen])

    rows = rows_for(prompt)
    asked = {prompt: rows}

    def extend(text, embeds, token_tags):
        """The states and tags of another prompt of this clip, with ideas of its own; the same ones when the prompt is the same."""
        if text not in asked:
            try:
                asked[text] = rows_for(text)
            except Exception as exc:                     # noqa: BLE001 -- the clip is worth more than its ideas
                asked[text] = None
                run.note(f"Ideas: none added to a later prompt, it stopped with an error ({type(exc).__name__}: {str(exc)[:200]})")
        return join(asked[text], embeds, token_tags)

    values["with_ideas"] = extend
    if rows is None:
        return []
    values["steered_prompt"], values["steered_tags"] = join(rows, values.get("steered_prompt", x), tags)
    return list(used)


def join(rows, embeds, tags):
    if rows is None:
        return embeds, tags
    rows = rows.to(device=embeds.device, dtype=embeds.dtype)
    return torch.cat([embeds, rows.unsqueeze(0)], 1), torch.cat([tags, tags.new_ones(len(rows))])
