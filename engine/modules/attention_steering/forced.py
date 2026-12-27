"""A fixed push instead of the learned one, to see what the steering does at a strength ratings never reach.

Works in the same blocks as the learned steering, at every step. Captures nothing, so the clip teaches nothing.
"""
from collections import Counter

import torch

from . import BASE_RANGE, FORCED, fast

LIMIT = 8.
FIRST, LAST = 10, 45


def amounts(settings, names=FORCED[:3]):
    """The amounts of these sliders, (prompt, previous frame, sound) unless told otherwise, when the push is forced, else None."""
    if not (settings or {}).get("force"):
        return None
    given = tuple(float(settings.get(name) or 0.) for name in names)
    if not all(abs(x) <= LIMIT for x in given):
        raise ValueError(f"Forced strength must be within ±{LIMIT:g}.")
    return given


def logit_limit(prompt, temporal=0.):
    """The learned steering's limit without its ceiling: it grows with the strength, so the same rows take part."""
    return .25 * max(1., abs(prompt)/BASE_RANGE, abs(temporal)/BASE_RANGE)


def toward_sound(q, k, layout, amount):
    """`q` with every video row changed as little as it takes to add `amount` to its mean score of the clip's sound over its mean score of the
    video, its score of the prompt left where it was. -> (the new q, how many heads took part), or (q, None) without a sound to look at.

    All of it follows from one change per head: the rows of the sound and the text are the same for every place of the video."""
    spans = {kind: (a, b) for a, b, kind in (getattr(layout, "segments", None) or ())}
    if q.ndim != 4 or q.shape != k.shape or not {"text", "audio", "video"} <= set(spans) or any(b <= a for a, b in spans.values()):
        return q, None
    a, b = spans["video"]
    scale = q.shape[-1] ** .5

    def middle(kind):
        first, end = spans[kind]
        return k[:, :, first:end].mean(2, True, dtype=torch.float32)

    video = middle("video")
    s, p = (middle("audio") - video) / scale, (middle("text") - video) / scale
    away = s - p * ((s * p).sum(-1, True) / p.square().sum(-1, True).clamp_min(1e-12))       # the part of the way to the sound that the prompt does not share
    reach = away.square().sum(-1, True)
    change = away * (amount / reach.clamp_min(1e-12))
    # As in steer(): no single score may move by more than the limit, and a sound that looks like the prompt has no way of its own.
    longest = torch.linalg.vector_norm(k, dim=-1, dtype=torch.float32).amax(2, keepdim=True).unsqueeze(-1)
    ok = (reach > 1e-4 * s.square().sum(-1, True)) & (change.norm(dim=-1, keepdim=True) * longest / scale <= logit_limit(amount))
    out = q.clone()
    out[:, :, a:b] += torch.where(ok, change, 0.).to(q.dtype)
    return out, torch.stack([ok.sum(), ok.new_tensor(ok.numel(), dtype=torch.long)])


def sample(run, prompt, temporal, sound=0.):
    from .server import steer
    state = run.hooks.state
    targets = f"forced strength, prompt {prompt:+.2f}, previous frame {temporal:+.2f}, sound {sound:+.2f}"
    if not (prompt or temporal or sound):
        run.note(f"Steering skipped, {targets}, every strength is zero")
        return
    limit = logit_limit(prompt, temporal)
    stats, ran = {"rows": [], "skips": Counter()}, fast.RAN.copy()
    heard, silent = [], False
    steps = set()
    failed = None
    reported = False

    def attention(call, q, k, v, info):
        nonlocal failed, silent
        block = info.get("block_index", -1)
        if failed is None and not state.probing and state.steps > 0 and isinstance(block, int) and FIRST <= block <= LAST:
            try:
                if prompt or temporal:
                    q = steer(q, k, info.get("layout"), prompt, temporal, None if reported else stats, limit)
                if sound:
                    q, heads = toward_sound(q, k, info.get("layout"), sound)
                    silent = silent or heads is None
                    if heads is not None and not reported:
                        heard.append(heads)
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
        took = of = 0
        for device in {h.device for h in heard}:
            x, y = torch.stack([h for h in heard if h.device == device]).sum(0).cpu().tolist()
            took, of = took + x, of + y
        said = f", sound in {took}/{of} heads" if of else ", no sound to look at in this clip" if silent else ""
        if not (total or of):
            run.note(f"Steering skipped, {targets}, " + (", ".join(stats["skips"]) or said.strip(", ") or "no indexed sampling attention calls"))
            return
        if total:
            said = (f", {changed}/{total} query rows changed ({changed/total:.1%}), rejected by conditioning {total-valid}, "
                    f"cap {valid-bounded}, precision {bounded-changed}, logit limit {limit:.2f}") + said
        run.note(f"Steering {'applied' if changed or took else 'skipped'}, {targets}, {len(steps)}/{state.steps} steps{fast.said(ran)}{said}. Nothing is learned from this clip.")

    run.hooks.add("attention", attention)
    run.hooks.add("step_after", report)
