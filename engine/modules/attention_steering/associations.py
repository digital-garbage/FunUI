"""Ideas a prompt already lights up in the text reader, handed to the video model as rows beside the prompt.

The reader turns every word of a prompt into a state. Those states lie closer to things that belong with the prompt (a boxer: a gym)
than to things that do not, but nothing of that is drawn, because a prompt's rows stay about its own words. Here a few of these
neighbours are drawn, with a temperature, and their own states are added after the prompt. The prompt's rows are not touched.

Ratings move the odds: what was in liked clips, and what is close to it, comes up more often, what was in disliked ones less.
"""
import random

import torch
import torch.nn.functional as F

from . import phrases

DEPTHS = (.6, .8, 1.)            # how deep in the reader the states are compared
TEMPERATURE = .25                # 0 would take the strongest link every time
SLOTS = (("scene", 2), ("action", 1), ("camera", 1))
NOTHING = 1.                     # how strong a link an action or a camera move needs before it beats adding none
STRONG = 3.                      # links flatten out here, so the middle ones get a chance beside the few a prompt lights up most
REACH = 3.                       # how far ratings can move a phrase, on the scale of the links
DOUBT = 1.                       # ratings needed before they count half
EXPLORE = .15                    # share of draws that leave out what was liked, so that something better can still be found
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
        usual = [tokenizer.encode_text(t) for t in phrases.USUAL]
        got = _read(encoder, usual, self.taps).float().cpu()
        seen = [self._near(got[i, :, :len(row)]) for i, row in enumerate(usual)]
        self.usual = {k: (torch.stack([s[k] for s in seen]).mean(0), torch.stack([s[k] for s in seen]).std(0).clamp_min(1e-6)) for k in phrases.KINDS}

    def _near(self, states):
        """[taps, S, C] -> for each kind [taps, phrases]: how close the prompt's nearest word comes. The first token is a fixed marker in this reader, not a word."""
        states = states[:, 1:] if states.shape[1] > 1 else states
        return {k: (F.normalize((states - self.center[k]) / self.spread[k], dim=-1) @ self.unit[k].transpose(1, 2)).amax(1) for k in phrases.KINDS}

    def links(self, encoder, tokenizer, prompt):
        """For each kind [phrases]: how much more this prompt lights a phrase up than ordinary prompts do, in their spreads."""
        ids = tokenizer.encode_text(prompt)
        near = self._near(_read(encoder, [ids], self.taps)[0].float().cpu())
        return {k: ((near[k] - self.usual[k][0]) / self.usual[k][1]).mean(0) for k in phrases.KINDS}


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


def draw(links, held, prompt, votes, seed):
    """-> the indices of the drawn phrases. The same seed, prompt and ratings give the same ideas."""
    rng = random.Random(seed)
    out = []
    for kind, count in SLOTS:
        m = held.members[kind]
        link = STRONG * torch.tanh(links[kind] / STRONG)
        said = torch.tensor([_said(prompt, phrases.ALL[i][1]) for i in m])
        wish = wishes(held.unit[kind], [phrases.KEYS[i] for i in m], votes)
        for _ in range(count):
            push = wish.clamp_max(0) if rng.random() < EXPLORE else wish
            score = (link + REACH * push).masked_fill(said, -1e4)
            options = m + [None] if kind != "scene" else m
            if kind != "scene":
                score = torch.cat([score, torch.tensor([NOTHING])])
            odds = torch.softmax(score.double() / TEMPERATURE, 0).tolist()
            j = rng.choices(range(len(options)), odds)[0]
            if options[j] is not None:
                out.append(options[j])
                said[j] = True                                                # not twice in one clip
    return out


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
    votes = {int(k): (float(v[0]), float(v[1])) for k, v in plan.items()}
    seed = (values.get("sampling_manifest") or {}).get("seed")

    def work(encoder, tokenizer):
        if not supported(encoder):
            return None
        held = memory(encoder, tokenizer)
        return held, draw(held.links(encoder, tokenizer, prompt), held, prompt, votes, seed)

    with torch.no_grad():
        got = reader(work)
    if got is None or not got[1]:
        return []
    held, chosen = got
    base = values.get("steered_prompt", x)
    rows = torch.cat([held.rows[i] for i in chosen]).to(device=base.device, dtype=base.dtype)
    values["steered_prompt"] = torch.cat([base, rows.unsqueeze(0)], 1)
    values["steered_tags"] = torch.cat([tags, tags.new_ones(len(rows))])
    run.capture("ideas_v1", torch.tensor([phrases.KEYS[i] for i in chosen], dtype=torch.long, device="cpu"))
    run.note(f"Ideas added from {len(votes)} rated ones: " + ", ".join(phrases.ALL[i][1] for i in chosen))
    return chosen
