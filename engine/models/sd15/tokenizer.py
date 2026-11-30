"""The CLIP byte-pair tokenizer, without the transformers library.

Follows OpenAI's CLIP `simple_tokenizer` (MIT licence); the vocabulary and merge
files beside this one are OpenAI CLIP's. Lower-cases, cleans whitespace, splits
words the CLIP way and applies the merges.
"""

import functools
import html
import json
import re
from pathlib import Path
from typing import List

HERE = Path(__file__).resolve().parent / "tokenizer"

START, END = 49406, 49407
MAX_LENGTH = 77

_SPLIT = re.compile(
    r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[^\W\d_]+|\d|[^\s\w]+|_+""",
    re.IGNORECASE)


@functools.lru_cache()
def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def _pairs(word):
    return {(a, b) for a, b in zip(word, word[1:])}


class Tokenizer:
    def __init__(self, folder: Path = HERE):
        self.encoder = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
        merges = (folder / "merges.txt").read_text(encoding="utf-8").split("\n")[1:]
        self.ranks = {tuple(m.split()): i for i, m in enumerate(m for m in merges if m.strip())}
        self.byte_encoder = _bytes_to_unicode()
        self.cache = {}

    def _bpe(self, token: str) -> str:
        if token in self.cache:
            return self.cache[token]
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        pairs = _pairs(word)
        if not pairs:
            return token + "</w>"
        while True:
            bigram = min(pairs, key=lambda p: self.ranks.get(p, float("inf")))
            if bigram not in self.ranks:
                break
            first, second = bigram
            new, i = [], 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    new.extend(word[i:])
                    break
                new.extend(word[i:j])
                i = j
                if word[i] == first and i < len(word) - 1 and word[i + 1] == second:
                    new.append(first + second)
                    i += 2
                else:
                    new.append(word[i])
                    i += 1
            word = tuple(new)
            if len(word) == 1:
                break
            pairs = _pairs(word)
        out = " ".join(word)
        self.cache[token] = out
        return out

    def encode(self, text: str) -> List[int]:
        text = html.unescape(html.unescape(text))
        text = re.sub(r"\s+", " ", text).strip().lower()
        ids = []
        for token in _SPLIT.findall(text):
            token = "".join(self.byte_encoder[b] for b in token.encode("utf-8"))
            ids.extend(self.encoder[piece] for piece in self._bpe(token).split(" "))
        return ids

    def chunks(self, text: str) -> List[List[int]]:
        """77-token windows: start token, up to 75 tokens, end token, padded with the end token."""
        ids = self.encode(text)
        body = MAX_LENGTH - 2
        windows = [ids[i:i + body] for i in range(0, len(ids), body)] or [[]]
        return [[START] + w + [END] * (MAX_LENGTH - 1 - len(w)) for w in windows]
