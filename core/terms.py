"""A text as numbers: rating records keep these, never the text itself."""
import hashlib
import re

import numpy as np


def signature(text):
    # Keep order in adjacent pairs. No raw prompt in exported rating records.
    words = re.findall(r"\w+", text.casefold())
    terms = set(words) | {a + " " + b for a, b in zip(words, words[1:])}
    codes = sorted(int.from_bytes(hashlib.blake2b(t.encode(), digest_size=8).digest(), "little")
                   for t in terms)
    out = np.zeros(256, dtype=np.uint64)
    out[:min(len(codes), 256)] = codes[:256]
    return out
