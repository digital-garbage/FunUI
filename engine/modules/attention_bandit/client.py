"""The explorer's part on this computer: when a run is sent, draw this run's changes from the Taste key's ratings.

`prepare(run)` gets run.settings, run.taste (the key's Handle), run.cond (the pooled prompt of an earlier run
of the same prompt text, or None) and run.note; it returns (learned, capture): what the server applies, and
what this computer keeps beside the run until it is rated. The server adds the pooled prompt ("cond").
"""

import numpy as np

from . import learn as L

KIND = L.KIND


def prepare(run):
    s = run.settings
    taste = run.taste
    if taste is None:
        raise LookupError("off: set a Taste key first, it is what your ratings teach")
    manual = s.get("mode") == "manual"
    manual_spread = min(max(float(s.get("range", L.START_SPREAD)), L.SPREAD_MIN), L.SPREAD_MAX)
    focus, regions = bool(s.get("prompt_focus", True)), bool(s.get("regions", True))
    sound, layout = bool(s.get("sound", True)), bool(s.get("layout", False))
    layout_size = min(max(float(s.get("layout_size", 0.1)), 0.02), 0.3)
    layout_blocks, bad = L.parse_list(s.get("layout_blocks")) if layout else ([], [])
    for problem in bad:
        run.note(f"ignored layout block {problem}")
    layout_steps, bad = L.parse_list(s.get("layout_steps", "1")) if layout else ([], [])
    for problem in bad:
        run.note(f"ignored layout step entry: {problem}")
    layout_steps = sorted(i - 1 for i in layout_steps if i >= 1)
    layout = layout and bool(layout_blocks) and bool(layout_steps)
    blocks, bad = L.parse_list(s.get("blocks"))
    for problem in bad:
        run.note(f"ignored {problem}")
    if not blocks:
        raise ValueError(f"Attention explorer: no usable blocks in {s.get('blocks')!r}, so nothing would change.")
    groups = L.split(blocks)
    signature = [len(groups), blocks[0], blocks[-1]]
    if not sound:
        focus = False                  # the prompt's keys are read by the sound's rows too, and one call cannot tell them apart

    rows = taste.rows(KIND)
    rng = taste.rng()
    cond = run.cond
    weighted = L.weights_of(rows, cond)[0]
    plan = L.make_plan(rows, cond, signature, len(groups), focus, manual_spread if manual else None, regions, rng=rng)
    arms, tarms, rarms, spread = plan["arms"], plan["tarms"], plan["rarms"], plan["spread"]
    tfac = [1.0 + L.PROMPT_SCALE * spread * L.ARMS[a] for a in tarms] if focus else [1.0] * len(groups)
    if regions and not sound:
        rarms = list(rarms[:-1]) + [L.STAY]
    rfac = [1.0 + spread * L.ARMS[a] for a in rarms] if regions else [1.0] * len(L.REGIONS)
    factors = {str(b): [1.0 + spread * L.ARMS[a], tf] for g, a, tf in zip(groups, arms, tfac) for b in g}
    mode = L.draw(L.counts(rows, signature, 1, "larm", weighted, L.MODES + 1), rng,
                  head=L.LAYOUT_HEAD_START, stay=0)[0] if layout else 0

    capture = {"arms": np.array(arms), "sig": np.array(signature), "spread": np.array(float(spread), np.float32)}
    if layout:
        capture["larm"] = np.array([mode])
    if focus:
        capture["tarms"] = np.array(tarms)
    if regions:
        capture["rarms"] = np.array(rarms)
    known = "prompt not seen before" if cond is None else f"{plan['same']} of them this prompt"
    how = f"recipe liked {plan['recipe'][0]}x, disliked {plan['recipe'][1]}x" if plan["recipe"] else "exploring"
    changes = "; ".join(x for x in (
        L.describe(groups, arms, spread),
        L.describe(groups, tarms, L.PROMPT_SCALE * spread, ("weaker", "stronger"), "prompt ") if focus else "",
        L.describe([[n] for n in L.REGIONS], rarms, spread, what="clip regions ", blocks=False) if regions else "") if x)
    pushed = (f"layout mode {mode} of {L.MODES} ({layout_size:g}x, steps {L.ranges([i + 1 for i in layout_steps])}, "
              f"blocks {L.ranges(layout_blocks)})") if mode else ""
    run.note(f"key {taste.key!r}{' (frozen)' if taste.frozen else ''}, {L.tally(rows)}, {known}, {how}: "
             f"{'; '.join(x for x in (changes, pushed) if x) or 'no change this run'}")
    learned = {"factors": factors, "regions": rfac, "sound": sound, "prompt_focus": focus,
               "layout": {"mode": mode, "size": layout_size, "blocks": layout_blocks, "steps": layout_steps} if mode else None}
    return learned, capture
