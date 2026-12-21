"""Shared word identity and sampling limits for H3 conditioning."""
import hashlib
import re

CAPTURE = 128
CHANNELS = 1024
EDITS = 4
SKIP = frozenset("shot the and from with into that this for are was were has have had but then than "
                 "she his her their they its which while there these those also very using through".split())


def unique(text):
    ends = {}
    for match in re.finditer(r"[^\W\d_]{3,}", text):
        word = match[0].casefold()
        if word in SKIP:
            continue
        key = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=7).digest(), "big")
        ends[key] = None if key in ends else match.end()
    return {key: end for key, end in ends.items() if end is not None}


def channels(width):
    # The same positions in every record, including full-width legacy rows.
    n = min(CHANNELS, width)
    return [(2*i+1)*width//(2*n) for i in range(n)]
