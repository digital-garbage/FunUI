"""What the taste modules that read a prompt's pooled embedding share (Taste slider, Taste prompt nudge): the direction
liked prompts point in, relative to everything rated. Ported from v5; the rows arrive packed from the client."""

import base64

import numpy as np
import torch
import torch.nn.functional as F

KIND = "prompt_taste"
NAME = "pooled"
NEAREST, MIN_SIM = 3, 0.5
MIN_LIKED = 3               # v4: direction_count >= 3


def unpack(entry):
    """A client-packed array ({"dtype", "shape", "data"}) as a tensor."""
    a = np.frombuffer(base64.b64decode(entry["data"]), dtype=np.dtype(entry["dtype"])).reshape(entry["shape"]).copy()
    return torch.from_numpy(a)


def rated(packed):
    """The packed {"d", "r"} rows -> (descriptors [N, C] float, rewards [N] float), or (None, None) when there are none."""
    if not packed:
        return None, None
    return unpack(packed["d"]).float(), unpack(packed["r"]).float()


def direction(pooled, rewards, current=None, similar=False):
    """-> (unit vector | None, how it was found)."""
    liked = pooled[rewards > 0]
    if len(liked) < MIN_LIKED:
        return None, f"needs {MIN_LIKED} liked clips ({len(liked)} so far)"
    mean = pooled.mean(0)
    if similar and current is not None:
        current = current.detach().float().cpu()
        near = sorted(((float(F.cosine_similarity(p, current, dim=0)), p) for p in liked), key=lambda s: -s[0])[:NEAREST]
        near = [(s, p) for s, p in near if s >= MIN_SIM]
        if near:
            d = sum(s * F.normalize(p - mean, dim=0) for s, p in near)
            if d.norm() > 1e-8:
                return F.normalize(d, dim=0), f"from {len(near)} similar liked prompt(s)"
    d = liked.mean(0) - mean
    if d.norm() <= 1e-8:
        return None, "liked prompts don't differ from the rest yet"
    return F.normalize(d, dim=0), f"from {len(liked)} liked of {len(pooled)} rated"


def words_of(state, length):
    """The [S] bool mask of the prompt's own words (not reference-picture rows) of the run's conditioning, or all rows."""
    tags = (state.payload or {}).get("text_token_tags") if isinstance(state.payload, dict) else None
    if torch.is_tensor(tags) and tags.numel() == length:
        return tags == 1
    return torch.ones(length, dtype=torch.bool)


def pooled_words(embeds, words):
    """The mean of the word rows of [1, S, C] conditioning, on the CPU."""
    return embeds[0][words.to(embeds.device)].float().mean(0).detach().cpu()


class Taste:
    """One run's view of the prompt taste: keeps the run's pooled words beside its rating, and finds the direction once."""

    def __init__(self, run, packed, similar):
        self.run, self.state, self.similar = run, run.hooks.state, similar
        self.pooled, self.rewards = rated(packed)
        self.words = self.d = None
        self.how = None

    def look(self, embeds):
        """-> (word mask on the embeds' device, unit direction | None). The first call also records the run's pooled words."""
        if self.words is None:
            self.words = words_of(self.state, int(embeds.shape[1])).to(embeds.device)
            pooled = pooled_words(embeds, self.words)
            self.run.capture(NAME, pooled.half())
            if self.pooled is not None and self.pooled.shape[-1] != pooled.shape[-1]:
                self.pooled = self.rewards = None
                self.d, self.how = None, "the rated prompts were taught on another model's text width; rate a few clips on this model"
            elif self.pooled is None:
                self.d, self.how = None, f"needs {MIN_LIKED} liked clips (0 so far)"
            else:
                self.d, self.how = direction(self.pooled, self.rewards, pooled, self.similar)
            self.run.note(self.how)
        return self.words, self.d
