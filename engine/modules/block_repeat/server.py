"""Block repeat on the block hook: the block's output goes through the same block again."""

from shared import blocks as B


def in_window(step, total, steps):
    if steps == 0:
        return True
    return step >= total - steps if steps > 0 else step < -steps


def sample(run) -> None:
    s = run.settings
    n = B.block_count(run.model)
    chosen, problems = B.parse_blocks(s.get("blocks"), n)
    for problem in problems:
        run.note(f"ignored {problem}")
    if not chosen:
        raise ValueError(f"Block repeat: no usable blocks in {s.get('blocks')!r}, so nothing would repeat.")
    times, steps, video_only = int(s.get("times", 1)), int(s.get("steps", 0)), bool(s.get("video_only"))
    strength = float(s.get("strength", 1.0))
    state = run.hooks.state
    live = {"repeated": 0, "why": None}

    def repeat(inner, i, x):
        once = inner(x)
        if state.probing and not state.suggesting or state.reading or not in_window(state.step, state.steps, steps):
            return once
        span = B.video_rows(state.payload) if video_only else None
        if video_only and span is None:
            live["why"] = "could not find the picture rows, so 'video only' repeated everything this run"
        h = once.clone() if span or strength != 1.0 else once          # the blocks add their residual into their input: keep the single pass whole
        for _ in range(times):
            h = inner(h)
        live["repeated"] += 1
        if strength != 1.0:
            h.sub_(once).mul_(strength).add_(once)          # only what the extra passes added is scaled
        if span:
            out = once
            out[span[0]:span[1]] = h[span[0]:span[1]]
            return out
        return h

    for i in chosen:
        run.hooks.add("block", repeat, block=i)

    def report(i, x, denoised):
        if i + 1 < state.steps:
            return
        if live["why"]:
            run.note(live["why"])
        run.note(f"blocks {B.ranges(chosen)} run {times + 1}x each" + (", video only" if video_only else "")
                 + (f", strength {strength:g}" if strength != 1.0 else "")
                 + (f", {'last' if steps > 0 else 'first'} {abs(steps)} step(s)" if steps else "")
                 + f" ({live['repeated']} repeat(s))")

    run.hooks.add("step_after", report)
