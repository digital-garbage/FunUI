"""Prompt markup: the text part. Pure: strings in, character and token spans out.

Two markups, stripped in ONE left-to-right pass so every span indexes the
same clean text (stripping them one after another left the first list's
offsets pointing into a string that no longer existed):

* `(phrase:1.5)` / `[phrase:1.5]` -- weight. A logit bias of log(w) on that
  phrase's key positions: softmax(logits + log w) multiplies that key's share
  of the attention by w, which is what a weight is supposed to mean.
* `[A|B]` -- simultaneous actions: two things that happen at the same time.
  The prompt the model normally reads holds both ("A while B"); `variants` holds
  one prompt per option with the others left out, for the sampler to answer
  separately and merge (Step merging > Simultaneous actions).

Weighting only exists because the text is IN the attention sequence (H3's
single packed stream). Scaling embeddings would not work: Qwen's rows are
contextual hidden states, with no per-word magnitude to turn up.
"""

import math
import re

_NUM = r"-?(?:\d+\.\d*|\.\d+|\d+)"
_WEIGHTED = re.compile(r"(?<!\\)\(([^():]*?):\s*(" + _NUM + r")\s*\)")
_BRACKET_WEIGHTED = re.compile(r"(?<!\\)\[([^\[\]@|]*?):\s*(" + _NUM + r")\s*\]")
_TYPED_ALTERNATIVES = re.compile(r"(?<!\\)\[([^\[\]|]+(?:\|[^\[\]|]+)+)\]")
OPEN, SEP, CLOSE = "⟦", "¦", "⟧"          # core/shortcuts: how the app carries the options once it has split the raw text
_ALTERNATIVES = re.compile(OPEN + "([^" + OPEN + SEP + CLOSE + "]+(?:" + SEP + "[^" + OPEN + SEP + CLOSE + "]+)+)" + CLOSE)
_MARKUP = re.compile("|".join(p.pattern for p in (_ALTERNATIVES, _WEIGHTED, _BRACKET_WEIGHTED)))

# What the main prompt (the one read outside the merged steps) holds of an [A|B]: both joined, A only or B only.
MAIN_MODES = {"while": " while ", "space": " ", "first": None, "second": None}
MAX_OPTIONS = 2
# Below this a weight means "remove": log(0) is -inf, which is NaN the moment a
# query attends to nothing else.
MIN_WEIGHT = 1e-3
MASKED_BIAS = -30.0
# Past this a phrase wins every query regardless of content: the prompt reads as
# collapsing onto one word.
MAX_ABS_BIAS = 6.0
# Overlapping spans (a phrase and one of its own words) add, bounded at this
# multiple of the strongest single span -- a lone (word:2.0) still means 2.0.
OVERLAP_HEADROOM = 1.5


_INNER = re.compile(_WEIGHTED.pattern + "|" + _BRACKET_WEIGHTED.pattern)      # a weight written inside one option of an [A|B]


def _unweighted(option):
    """-> (the option without its weight markup, [(c0, c1, w)] into that text): `(red:1.3) car` -> "red car", [(0, 3, 1.3)]."""
    pieces, spans, pos, width = [], [], 0, 0
    for m in _INNER.finditer(option):
        pieces.append(option[pos:m.start()])
        width += len(pieces[-1])
        phrase, weight = (m.group(1), m.group(2)) if m.group(1) is not None else (m.group(3), m.group(4))
        spans.append((width, width + len(phrase), float(weight)))
        pieces.append(phrase)
        width += len(phrase)
        pos = m.end()
    pieces.append(option[pos:])
    return "".join(pieces), spans


def _flat(text):
    """A choice written inside another choice's option ([red|[big|small]], or a shortcut that holds one) becomes plain words there: only
    the outer one can be answered as separate prompts. A carrier left without its pair is dropped."""
    out, stack = [], []                        # stack: the pieces and options of every choice that is open
    for ch in text:
        if ch == OPEN:
            stack.append([[]])
        elif ch == SEP and stack:
            stack[-1].append([])
        elif ch == CLOSE and stack:
            opts = [o for o in ("".join(p).strip() for p in stack.pop()) if o]
            if stack:
                stack[-1][-1].append(" while ".join(opts))
            else:
                out.append(OPEN + SEP.join(opts) + CLOSE if len(opts) > 1 else "".join(opts))
        elif ch not in (SEP, CLOSE):
            (stack[-1][-1] if stack else out).append(ch)
    while stack:                               # never closed
        words = " ".join("".join(p) for p in stack.pop())
        (stack[-1][-1] if stack else out).append(words)
    return "".join(out)


def _options(raw):
    return [o.strip() for o in raw.split(SEP) if o.strip()]


def parse(text, pick=None, main="while"):
    """-> {"clean", "weighted": [(c0, c1, w)], "variants": [clean text per option], "extra": n}, char spans
    into `clean`. `clean` holds the options as `main` says ("while": "A while B", "space": "A B", "first"/"second":
    that option alone); with `pick` k it holds option k of each [A|B] instead (how the variants are made)."""
    out = {"clean": text or "", "weighted": [], "variants": [], "extra": 0}
    if not text or ("(" not in text and "[" not in text and OPEN not in text and CLOSE not in text):
        return out
    while (inner := _TYPED_ALTERNATIVES.sub(lambda m: OPEN + SEP.join(m.group(1).split("|")) + CLOSE, text)) != text:
        text = inner
    text = _flat(text)
    pieces, pos, width, found = [], 0, 0, 0
    for m in _MARKUP.finditer(text):
        pieces.append(text[pos:m.start()])
        width += len(pieces[-1])
        if m.group(1) is not None:
            parts = [_unweighted(o) for o in _options(m.group(1))]
            opts, inner = [t for t, _ in parts], [sp for _, sp in parts]
            shown = list(range(len(opts)))         # which options the phrase holds, in order
            if len(opts) < 2:                      # "[x|]": nothing to be simultaneous with
                phrase = opts[0] if opts else ""
            else:
                found = max(found, len(opts))
                if pick is None and main in ("first", "second"):
                    pick_here = 0 if main == "first" else 1
                elif pick is None:
                    pick_here = None
                else:
                    pick_here = pick
                joiner = MAIN_MODES.get(main, " while ")
                phrase = (joiner.join(opts) if pick_here is None else opts[min(pick_here, len(opts) - 1)])
                shown = list(range(len(opts))) if pick_here is None else [min(pick_here, len(opts) - 1)]
            at = 0
            for i in shown:                        # weights written inside an option still weigh that option's words
                out["weighted"] += [(width + at + c0, width + at + c1, w) for c0, c1, w in inner[i]]
                at += len(opts[i]) + (len(MAIN_MODES.get(main, " while ") or "") if len(opts) > 1 and len(shown) > 1 else 0)
        else:
            phrase = m.group(2) if m.group(2) is not None else m.group(4)
            weight = m.group(3) if m.group(3) is not None else m.group(5)
            out["weighted"].append((width, width + len(phrase), float(weight)))
        pieces.append(phrase)
        width += len(phrase)
        pos = m.end()
    pieces.append(text[pos:])
    out["clean"] = "".join(pieces)
    if found >= 2 and pick is None:
        out["variants"] = [parse(text, pick=k)["clean"] for k in range(min(found, MAX_OPTIONS))]
        out["extra"] = max(0, found - MAX_OPTIONS)
    return out


def token_spans(offsets, char_spans):
    """Char spans -> (tok0, tok1, *rest) using a tokenizer's offset mapping."""
    out = []
    for c0, c1, *rest in char_spans:
        toks = [i for i, (a, b) in enumerate(offsets) if a < c1 and b > c0]
        if toks:
            out.append((toks[0], toks[-1] + 1, *rest))
    return out


def bias_value(weight):
    if weight <= MIN_WEIGHT:
        return MASKED_BIAS
    return max(-MAX_ABS_BIAS, min(MAX_ABS_BIAS, math.log(weight)))
