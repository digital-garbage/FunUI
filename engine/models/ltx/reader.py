"""LTX's Gemma as the text reader that modules working on the words ask for (Ideas): phrases read into the states they are compared by,
and into the same rows a prompt is made of. The projection to the denoiser's text takes each word on its own, so a phrase's rows are
exactly what the whole pipeline would make of those words."""

from types import SimpleNamespace
from typing import NamedTuple

import torch

__all__ = ["Conditioning", "Reader", "Words"]

AT_ONCE = 32                   # sequences read together: every layer's states are held until the projection has them


class Conditioning(NamedTuple):
    embeds: torch.Tensor       # [1, words, video + audio width], before the denoiser's own text blocks
    token_tags: torch.Tensor   # 1 for each word


def conditioning(embeds) -> Conditioning:
    return Conditioning(embeds, torch.ones(embeds.shape[1], dtype=torch.long))


class Words:
    """The tokenizer as the reader is asked: a piece of text without the start token, which `Reader` puts in front itself."""

    no_offsets = True          # where a word stands in the text is not told

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def encode_text(self, text: str) -> list:
        return self.tokenizer(text)[1:]


class Reader:
    cfg = SimpleNamespace(hidden_taps=None)

    def __init__(self, gemma, projection, start: int):
        self.gemma, self.projection, self.start = gemma, projection, start
        self.model = gemma.model
        self.compute_dtype = torch.float32

    @torch.no_grad()
    def read(self, ids: list, taps: tuple, rows: bool = False):
        """Token lists -> ([n, taps, longest, hidden], [n, longest, width] or None). A tap of t is what layer t gives."""
        device = self.model.embed_tokens.weight.device
        longest = max(map(len, ids))
        dtype = torch.bfloat16 if device.type == "cuda" and self.compute_dtype == torch.float32 else self.compute_dtype
        states, projected = [], []
        for at in range(0, len(ids), AT_ONCE):
            filled = torch.tensor([[self.start, *row] + [0] * (longest - len(row)) for row in ids[at:at + AT_ONCE]], dtype=torch.long, device=device)
            kept = {}

            def every():
                for i, x in enumerate(self.gemma.hidden_states(filled, dtype)):
                    if i in taps:
                        kept[i] = x[:, 1:]
                    yield x

            if rows:
                projected.append(self.projection(every())[:, 1:])
            else:
                for _ in every():
                    pass
            states.append(torch.stack([kept[t] for t in taps], 1))
        return torch.cat(states), torch.cat(projected) if rows else None
