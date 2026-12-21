"""Local retrieval for rated trials. No encoder pass for a new prompt."""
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


def matching(rows, text, cond):
    """Prefer compatible history. Use lexical overlap only without both embeddings."""
    from engine.modules.attention_bandit.learn import SAME, similarity

    current = set(signature(text)) - {0} if text else set()
    matches = []
    for row in rows:
        data = row["rows"]
        sim = similarity(cond, data.get("cond"))
        if sim is not None:
            if sim >= SAME:
                matches.append(row)
        elif current and "terms_v1" in data:
            other = set(data["terms_v1"].ravel()) - {0}
            if len(current & other) >= .6 * len(current | other):
                matches.append(row)
    return matches
