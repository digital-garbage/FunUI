"""Seed search on the starting noise: each candidate gets one probed step, the judge picks."""

import torch

from backend.sampling.judge import describe, judge_from


def candidate(noise, seed, k):
    """The k-th other starting noise for `noise` (a list of parts): fresh and fixed by the seed."""
    gen = torch.Generator().manual_seed(int(seed) + 7919 * k)
    return [torch.randn(n.shape, generator=gen).to(n) for n in noise]


def sample(run) -> None:
    got = run.learned or {}
    if "rows" not in got:
        raise ValueError("Seed search: the request carries no rated first steps (they are sent from your computer with the run; "
                         "this request came from elsewhere).")
    count = max(2, min(8, int(run.settings.get("candidates", 3))))
    judge = judge_from(got["rows"]) if got.get("rows") else None
    state = run.hooks.state

    def search(raw, edit, probe):
        """`raw` is the seeded noise before any module's edit; each candidate gets the same edit, so a switched seed keeps (say) Step merging's
        noise mix. The edit runs last on the noise that is kept, so what it records beside the rating is the kept noise's."""
        if judge is None:
            run.note("learning: not enough rated first steps with both kinds yet, your seed is used")
            return edit(raw)
        if raw[0].shape[0] != 1:
            run.note("inactive: batched noise is not searched")
            return edit(raw)
        tries = 1 if got.get("frozen") else count
        if tries == 1:
            return edit(raw)                                   # frozen: the seed you asked for, no probe to pay for
        payload = state.payload if isinstance(state.payload, dict) else {}
        base = int(payload.get("seed") or 0)
        scored = []
        for k in range(tries):
            cand = raw if k == 0 else candidate(raw, base + k, k)
            scored.append((judge.score(probe(edit(cand))), k, cand))
        score, k, best = max(scored, key=lambda s: s[0])
        run.note(("kept your seed" if k == 0 else f"switched to candidate {k + 1}")
                 + f" of {tries} (scores {', '.join(f'{s:.3f}' for s, _k, _c in scored)})")
        return edit(best)

    run.values["seed_search"] = search

    def first(i, x, denoised):
        if i == 0:
            run.capture("first", describe(state.video_of(denoised)[0].detach()).half())

    run.hooks.add("step_after", first)
