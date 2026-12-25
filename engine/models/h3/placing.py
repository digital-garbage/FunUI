"""Where the user's prompt words sit in H3's encoded text, for features that weight words or swap options (Prompt markup)."""

import torch
import torch.nn.functional as F

from shared import markup as mk


def place(tokenizer, text, seq_len, *, verify=False):
    """(first row of the prompt, [(char start, char end) per token]) for `text` as the LAST text of an encoded sequence of
    `seq_len` rows, or None when the tokenizer's pieces do not match the ids the encoder read."""
    ids = tokenizer.encode_text(text)
    n = len(ids)
    if n == 0 or n > seq_len:
        return None
    encoded = tokenizer.tokenizer.encode(text, add_special_tokens=False)
    if verify and list(ids) != list(encoded.ids):
        return None
    offsets = list(encoded.offsets)
    if len(offsets) != n:
        return None
    return seq_len - n, offsets


def spans_of(tokenizer, clean, weighted, seq_len):
    """{"base", "spans": [(tok0, tok1, weight)], "length"} for the weighted phrases of `clean`, or None."""
    got = place(tokenizer, clean, seq_len)
    if got is None:
        return None
    base, offsets = got
    return {"base": base, "length": seq_len, "n": len(offsets), "spans": mk.token_spans(offsets, weighted)}


def option_embeds(encode, tokenizer, base_embeds, base_rows, variants):
    """One whole conditioning per option: `base_embeds` [1, S, D] with the prompt's rows (starting at `base_rows`) replaced by the
    rows of that option's own prompt, brought to the same length by a linear stretch along the token axis (a smoothing, not a word
    alignment). `encode(text)` -> H3Conditioning. Returns None when one option cannot be placed."""
    seq = base_embeds.shape[1]
    n = seq - base_rows
    out = []
    for text in variants:
        cond = encode(text)
        got = place(tokenizer, text, cond.embeds.shape[1])
        if got is None:
            return None
        rows = cond.embeds[:, got[0]:]
        if rows.shape[1] != n:
            rows = F.interpolate(rows.float().transpose(1, 2), size=n, mode="linear", align_corners=True).transpose(1, 2).to(rows.dtype)
        raw = base_embeds.clone()
        raw[:, base_rows:] = rows.to(device=raw.device, dtype=raw.dtype)
        out.append(raw)
    return out
