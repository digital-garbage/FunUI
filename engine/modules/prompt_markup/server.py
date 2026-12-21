"""Prompt markup: tells the model to read the markup, and biases the weighted words' keys in attention."""

import torch

from shared import markup as mk


def key_bias(spans, base, seq_len, device, dtype):
    """[1, 1, 1, seq_len] additive bias for (tok0, tok1, w) spans, the prompt starting at row `base`; None when nothing is weighted."""
    bias, strongest = None, 0.0
    for t0, t1, weight in spans:
        b = mk.bias_value(weight)
        if b == 0.0 or t1 <= t0:
            continue
        if bias is None:
            bias = torch.zeros(1, 1, 1, seq_len, device=device, dtype=dtype)
        bias[..., base + t0:base + t1] += b
        strongest = max(strongest, abs(b))
    if bias is not None:
        limit = min(mk.MAX_ABS_BIAS, strongest * mk.OVERLAP_HEADROOM)
        bias.clamp_(min=-limit, max=limit)
    return bias


def prepare(run) -> None:
    run.values["markup"] = True                    # the model reads the prompt through the markup parser
    cache = {}

    def attention(call, q, k, v, info):
        placed = run.values.get("placed")
        if (not placed or not placed.get("spans") or not run.values.get("own_prompt", True) or k.dim() != 4
                or q.shape[2] != k.shape[2] or k.shape[2] <= placed["length"]):          # a timed prompt of a streamed clip has other words at these places
            return call(q, k, v, info)
        key = (int(k.shape[2]), k.device, k.dtype)
        if key not in cache:
            cache[key] = key_bias(placed["spans"], placed["base"], *key)
        bias = cache[key]
        if bias is None:
            return call(q, k, v, info)
        return call(q, k, v, {**(info or {}), "key_bias": bias})         # applied by the innermost attention, which then runs dense

    run.hooks.add("attention", attention)
    run.note("reads (word:1.5) weights and [a|b] options")
