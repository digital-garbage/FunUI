"""A fixed push instead of the learned one, to see what the steering does at a strength ratings never reach.

Works in the same blocks as the learned steering, at every step. Captures nothing, so the clip teaches nothing.
"""
from collections import Counter

import torch

from . import BASE_RANGE, FORCED, fast

LIMIT = 8.
FIRST, LAST = 10, 45


def amounts(settings, names=FORCED[:2]):
    """The amounts of these sliders, (prompt, previous frame) unless told otherwise, when the push is forced, else None."""
    if not (settings or {}).get("force"):
        return None
    pair = tuple(float(settings.get(name, 0.)) for name in names)
    if not all(abs(x) <= LIMIT for x in pair):
        raise ValueError(f"Forced strength must be within ±{LIMIT:g}.")
    return pair


def logit_limit(prompt, temporal):
    """The learned steering's limit without its ceiling: it grows with the strength, so the same rows take part."""
    return .25 * max(1., abs(prompt)/BASE_RANGE, abs(temporal)/BASE_RANGE)


def sample(run, prompt, temporal):
    from .server import steer
    state = run.hooks.state
    targets = f"forced strength, prompt {prompt:+.2f}, previous frame {temporal:+.2f}"
    if not (prompt or temporal):
        run.note(f"Steering skipped, {targets}, both strengths are zero")
        return
    limit = logit_limit(prompt, temporal)
    stats, ran = {"rows": [], "skips": Counter()}, fast.RAN.copy()
    steps = set()
    failed = None
    reported = False

    def attention(call, q, k, v, info):
        nonlocal failed
        block = info.get("block_index", -1)
        if failed is None and (state.suggesting or not state.probing) and state.steps > 0 and isinstance(block, int) and FIRST <= block <= LAST:
            try:
                q = steer(q, k, info.get("layout"), prompt, temporal, None if reported or state.suggesting else stats, limit)
                steps.add(state.step)
            except Exception as exc:                 # noqa: BLE001 -- the clip is worth more than the steering
                failed = f"{type(exc).__name__}: {str(exc)[:200]}"
                run.note(f"Steering skipped, {targets}, it stopped with an error: the rest of this clip runs without it ({failed})")
        return call(q, k, v, info)

    def report(i, x, denoised):
        nonlocal reported
        if reported or failed is not None or i != state.steps - 1:
            return
        reported = True
        total = sum(n for _, n, _ in stats["rows"])
        valid = bounded = changed = 0
        for device in {d for d, _, _ in stats["rows"]}:          # one read per card
            a, b, c = torch.stack([counts for d, _, counts in stats["rows"] if d == device]).sum(0).cpu().tolist()
            valid, bounded, changed = valid + a, bounded + b, changed + c
        if not total:
            run.note(f"Steering skipped, {targets}, " + (", ".join(stats["skips"]) or "no indexed sampling attention calls"))
            return
        run.note(f"Steering {'applied' if changed else 'skipped'}, {targets}, {changed}/{total} query rows changed "
                 f"({changed/total:.1%}), {len(steps)}/{state.steps} steps{fast.said(ran)}, rejected by conditioning {total-valid}, "
                 f"cap {valid-bounded}, precision {bounded-changed}, logit limit {limit:.2f}. Nothing is learned from this clip.")

    run.hooks.add("attention", attention)
    run.hooks.add("step_after", report)
